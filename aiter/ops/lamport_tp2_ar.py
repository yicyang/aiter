# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from ..jit.core import compile_ops

MD_NAME = "module_lamport_tp2_ar"


@compile_ops(MD_NAME)
def lamport_tp2_alloc(bytes: int) -> int: ...


@compile_ops(MD_NAME)
def lamport_tp2_free(ptr: int) -> None: ...


@compile_ops(MD_NAME)
def lamport_tp2_ipc_handle(ptr: int) -> torch.Tensor: ...


@compile_ops(MD_NAME)
def lamport_tp2_open_ipc_handle(handle: torch.Tensor) -> int: ...


@compile_ops(MD_NAME)
def lamport_tp2_close_ipc_handle(ptr: int) -> None: ...


@compile_ops(MD_NAME)
def lamport_tp2_fill_sentinel(ptr: int, elems: int) -> None: ...


@compile_ops(MD_NAME)
def lamport_tp2_ar_rmsnorm(
    inp: torch.Tensor,
    residual_in: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor | None,
    residual_out: torch.Tensor,
    q_out: torch.Tensor | None,
    scale_out: torch.Tensor | None,
    local_buf: int,
    peer_buf: int,
    counter: torch.Tensor,
    slot_elems: int,
    eps: float,
) -> None: ...
