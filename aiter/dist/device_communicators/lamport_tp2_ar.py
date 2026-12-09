# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""TP2 Lamport one-shot all-reduce + residual add + RMSNorm (+ per-token FP8).

For decode-sized batches on two GPUs: each rank stores its partial into the
peer's uncached receive slot and polls its own slot, so a call costs one
one-way xGMI latency and no barrier. Slots rotate by a device counter, which
makes the op CUDA-graph safe as long as both ranks issue the same sequence of
calls (true for tensor-parallel decode).
"""

import torch
import torch.distributed as dist

from aiter import dtypes
from aiter.ops import lamport_tp2_ar as ops

NUM_SLOTS = 3  # LAMPORT_TP2_NUM_SLOTS


class LamportTP2AllReduce:
    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        max_tokens: int = 64,
        max_hidden: int = 4096,
    ) -> None:
        """``group`` must be a non-NCCL (e.g. gloo) group of exactly two ranks."""
        if dist.get_world_size(group) != 2:
            raise ValueError("LamportTP2AllReduce needs exactly two ranks")
        if max_hidden % 8 or max_hidden > 4096:
            raise ValueError("max_hidden must be a multiple of 8 and at most 4096")
        self.rank = dist.get_rank(group)
        self.device = torch.device(device)
        self.max_tokens = max_tokens
        self.max_hidden = max_hidden
        self.slot_elems = max_tokens * max_hidden
        self.local = self.peer = 0
        with torch.cuda.device(self.device):
            self.local = ops.lamport_tp2_alloc(NUM_SLOTS * self.slot_elems * 2)
            ops.lamport_tp2_fill_sentinel(self.local, NUM_SLOTS * self.slot_elems)
            torch.cuda.synchronize()
            handles = [None, None]
            dist.all_gather_object(
                handles, ops.lamport_tp2_ipc_handle(self.local).tolist(), group=group
            )
            self.peer = ops.lamport_tp2_open_ipc_handle(
                torch.tensor(handles[1 - self.rank], dtype=torch.uint8)
            )
            self.counter = torch.zeros(2, dtype=torch.int32, device=self.device)
        dist.barrier(group=group)

    def eligible(self, inp: torch.Tensor) -> bool:
        return (
            inp.dim() == 2
            and inp.dtype == torch.bfloat16
            and inp.is_contiguous()
            and inp.shape[-1] % 8 == 0
            and inp.shape[-1] <= self.max_hidden
            and 0 < inp.shape[0] <= self.max_tokens
        )

    def fused_ar_rms(
        self,
        inp: torch.Tensor,
        residual_in: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        quant: bool = False,
        emit_bf16: bool = True,
    ) -> tuple[torch.Tensor | None, ...]:
        """Returns ``(out, residual_out)``; with ``quant``,
        ``(fp8, residual_out, scale[M, 1])`` and, if ``emit_bf16``, the bf16
        ``out`` as a fourth element. ``weight`` is the effective norm weight
        (``1 + w`` for Gemma norms)."""
        residual_in = residual_in.contiguous()
        m, h = inp.shape
        out = torch.empty_like(inp) if (not quant or emit_bf16) else None
        residual_out = torch.empty_like(inp)
        q = s = None
        if quant:
            q = torch.empty(m, h, dtype=dtypes.fp8, device=inp.device)
            s = torch.empty(m, 1, dtype=torch.float32, device=inp.device)
        ops.lamport_tp2_ar_rmsnorm(
            inp,
            residual_in,
            weight,
            out,
            residual_out,
            q,
            s,
            self.local,
            self.peer,
            self.counter,
            self.slot_elems,
            eps,
        )
        if not quant:
            return out, residual_out
        if emit_bf16:
            return q, residual_out, s, out
        return q, residual_out, s

    def close(self) -> None:
        if self.peer:
            ops.lamport_tp2_close_ipc_handle(self.peer)
            self.peer = 0
        if self.local:
            ops.lamport_tp2_free(self.local)
            self.local = 0
