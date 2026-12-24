"""Kernel time per layer of three GDN verifies on gfx942:

  triton  ATOM's ReplaySSM verify: causal conv, gating, serial recurrence (KV checkpoint)
  replay  aiter's fused verify on ReplaySSM records (VK checkpoint)
  full    aiter's fused verify on full per-step states (ROCm/aiter#8792)

Usage: PYTHONPATH=<aiter>:<ATOM> python replay_kernel_time.py [capacity] [--tp 1 2 4] [--batch 1 8 32]
"""

import argparse
import statistics

import torch
from aiter.ops.flydsl.gdn_decode import (
    fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl as fused_verify,
)
from atom.model_ops.attention_gdn import fused_gdn_gating
from atom.model_ops.fla_ops.replayssm import (
    replayssm_flush_wait,
    replayssm_gated_delta_rule,
)
from atom.model_ops.mamba_ops.causal_conv1d import causal_conv1d_update
from torch.profiler import ProfilerActivity, profile

D, T, BF16 = 128, 4, torch.bfloat16
WARM_UP, ROUNDS = 100, 60  # the clock settles during the warm-up
torch.set_default_device("cuda")


class Case:
    def __init__(self, tp, batch, cap):
        H, HV = 16 // tp, 48 // tp
        self.H, self.HV, self.B = H, HV, batch
        self.C = C = 2 * H * D + HV * D
        slots = batch + 3
        torch.manual_seed(0)
        self.qkvz = torch.randn(batch * T, C + HV * D, dtype=BF16)
        self.ba = torch.randn(batch * T, 2 * HV, dtype=BF16)
        self.weight = torch.randn(C, 4, dtype=BF16) * 0.5
        self.A_log = torch.rand(HV)
        self.dt_bias = torch.randn(HV, dtype=BF16)
        self.conv = torch.randn(slots, C, 3, dtype=BF16)
        self.vk = torch.randn(slots, HV, D, D) * 0.1
        self.kv = self.vk.transpose(-1, -2).contiguous()
        k = torch.nn.functional.normalize(torch.randn(slots, HV, cap, D), dim=-1)
        self.k, self.u = k.to(BF16), torch.randn(slots, HV, cap, D, dtype=BF16) * 0.1
        self.g = -torch.rand(slots, HV, cap) * 0.1
        self.length = torch.zeros(slots, dtype=torch.int32)
        self.slots = torch.arange(1, batch + 1, dtype=torch.int32)
        self.rows = torch.arange(batch, dtype=torch.int32)
        self.window = w = torch.zeros(slots, C, T + 2, dtype=BF16)
        self.windows = w.as_strided(
            (slots, T, C, 3), (w.stride(0), w.stride(2), w.stride(1), w.stride(2))
        )
        self.states = torch.zeros(slots, T, HV, D, D)
        self.out, self.z = (torch.zeros(batch * T, HV, D, dtype=BF16) for _ in "oz")
        self.arrivals = torch.zeros(slots, HV, dtype=torch.int32)
        self.starts = torch.arange(0, batch * T + 1, T, dtype=torch.int32)

    def fused(self, states, records):
        fused_verify(
            self.qkvz, self.ba, self.conv, self.weight, self.A_log, self.dt_bias,
            self.vk, self.out, self.slots, states, self.rows, self.windows, self.H, T,
            self.z, qkvz_layout="flat", **records,
        )  # fmt: skip

    def full(self):
        self.fused(self.states, {})

    def replay(self):
        self.fused(None, {"replay_records": (self.k, self.u, self.g, self.length)})

    def triton(self):
        n = self.B * T
        q, k, v = causal_conv1d_update(
            self.qkvz[:, : self.C], self.window, self.weight, self.H * D, self.HV * D,
            None, "silu", conv_state_indices=self.rows.view(-1, 1),
            conv_state_indices_in=self.slots.view(-1, 1), conv_state_in=self.conv,
            num_accepted_tokens=torch.ones_like(self.slots), query_start_loc=self.starts,
            max_query_len=T, validate_data=False,
        )  # fmt: skip
        g, beta = fused_gdn_gating(
            self.A_log, self.ba[:, self.HV :], self.ba[:, : self.HV], self.dt_bias
        )
        replayssm_gated_delta_rule(
            q=q.view(1, n, self.H, D), k=k.view(1, n, self.H, D),
            v=v.view(1, n, self.HV, D), g=g, beta=beta, ckpt=self.kv, buf_k=self.k,
            buf_u=self.u, buf_g=self.g, flush_arrivals=self.arrivals,
            flush_wait=replayssm_flush_wait(), write_pos=self.length,
            slot_idx=self.slots, cu_seqlens=self.starts, max_query_len=T,
            use_qk_l2norm_in_kernel=True, route="serial", o=self.out,
        )  # fmt: skip


def path_of(kernel):
    if "gdn_verify" in kernel:
        return "replay" if "_rec" in kernel else "full"
    parts = ("gating", "conv1d_update", "replayssm_fwd")
    return "triton" if any(p in kernel for p in parts) else None


def measure(case, evict):
    def round_():
        for run in (case.triton, case.replay, case.full):
            evict.zero_()  # the caches hold other layers' data when a layer starts
            torch.cuda._sleep(3_000_000)  # a backlog: an idle GPU lowers its clock
            run()

    for _ in range(WARM_UP):
        round_()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(ROUNDS):
            round_()
        torch.cuda.synchronize()
    times = {}
    for e in prof.events():
        if e.device_type.name == "CUDA" and path_of(e.name):
            times.setdefault(e.name.split("(")[0], []).append(e.device_time)
    total = dict.fromkeys(("triton", "replay", "full"), 0.0)
    for kernel, samples in times.items():
        total[path_of(kernel)] += statistics.median(samples)
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capacity", type=int, nargs="?", default=16)
    parser.add_argument("--tp", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32])
    args = parser.parse_args()
    evict = torch.empty(512 << 20, dtype=torch.uint8)
    for tp in args.tp:
        for batch in args.batch:
            case = Case(tp, batch, args.capacity)
            for step, held in (("append", T), ("flush", args.capacity - T)):
                case.length.fill_(held)
                us = measure(case, evict)
                line = " ".join(f"{name} {t:.1f}" for name, t in us.items())
                print(f"TP{tp} batch {batch} {step}: {line} us", flush=True)
