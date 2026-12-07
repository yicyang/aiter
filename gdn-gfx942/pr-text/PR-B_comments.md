## Summary

Adds a fused Gated DeltaNet decode and a fused chain MTP verify for gfx942 with an fp32 SSM state. One FlyDSL kernel per layer reads the in_proj rows and runs the causal conv1d update, the gating, the q/k L2 norm and the delta-rule recurrence. Nothing dispatches to it by default. Callers opt in through `gdn_fused_decode_supported()`, which accepts only gfx942 and the Qwen3.8 head counts, shapes and layout; every other model keeps its current path.

![Decode and MTP verify: conv update + recurrence fused into one launch](https://raw.githubusercontent.com/yicyang/aiter/a463d2298c85c059de796939066c90f4c94ed77d/gdn-gfx942/pr-b-gdn-decode-verify-fusion.png)

## Motivation

On gfx942 with an fp32 state, the Qwen3.5/3.8 linear-attention decode needs two launches with the current ops: `causal_conv1d_update_sglang_flydsl`, then `flydsl_gdr_decode` (decode) or `flydsl_gdr_mtp_sglang` (verify). The conv output goes to HBM and back between them. The Gluon `fused_gdn_decode_qkvz` fuses the same chain, but it is gfx950-only.

## Changes

- `aiter/ops/flydsl/gdn_decode.py` (new): public wrappers
  - `fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl` (T = 1)
  - `fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl` (T draft tokens, topk 1, the SSM state is only read)
  - `gdn_fused_decode_supported()`: True only on gfx942 (`get_gfx_runtime()`) with:
    - the Qwen3.8 per-rank head counts `(num_k_heads, HV)` in `(16, 48), (8, 24), (4, 12)` (TP1/2/4);
    - the flat `[q|k|v|z]` layout;
    - bf16 activations, width-4 conv, fp32 `A_log`, fp32 `[slots, HV, 128, 128]` state;
    - as many `ba` rows as `qkvz` rows, and a conv state pool with at least `conv_dim` channels;
    - base addresses aligned to each load width (`ba`, bf16 `dt_bias` and `A_log`: 4 bytes, read as aligned dwords; conv weights: 8 bytes; SSM state: 16 bytes);
    - every tensor on the same GPU.
  - The two ops re-run this probe and raise `ValueError` on a miss, so the kernels never run off gfx942 or off these shapes, even if a caller skips the probe.
  - `qkvz_layout` is a required keyword (no default; same name as in the gfx950 `fused_gdn_decode_qkvz`, which defaults to `"interleaved"`): `"interleaved"` (Qwen3-Next) has the same shapes but another element order, so the probe returns False and the ops raise.
  - Every size, layout and dtype check of the two ops raises `ValueError` (not `assert`, which `python -O` strips).
- `aiter/ops/flydsl/kernels/gdn/decode_fused.py`, `verify_fused.py` (new, in the GDN kernel folder `kernels/gdn/`): one workgroup per (request, v-head), 256 threads.
  - Conv + SiLU with the same bf16 rounding as the Triton kernels; softplus uses `log1p`, which keeps precision for very negative gates. The conv state is shifted in place. The q/k channels, shared by `HV/H` workgroups, are written back by the last reader (per-(request, k-head) arrival counter, reset by that reader).
  - The 64 KB state slice is loaded with all 16 `dwordx4` loads issued before the first wait, with the `nt` cache policy.
  - Verify writes each step's state and conv window to the intermediate caches. Pad rows (`index < 0`) write a zero output and no cache.
- The ops also check that every output, index and intermediate-cache tensor is on the input's GPU, that the intermediate conv window has at least `conv_dim` channels, that in_proj rows and the o/z outputs each stay within 32-bit buffer offsets (to the end of the last row; broadcast in_proj rows do not bound the outputs), that a request's T steps of intermediate state and conv window stay within 32-bit offsets of its row, that the pools and intermediate caches are not empty when there are requests, that the conv state and window have a unit-stride axis (the in_proj, conv state and conv window layouts each get their own compiled handle), and that verify gets 1 to 8 draft tokens (its LDS holds 2 KiB per token; 8 tokens compile to 166 VGPR, no scratch). An empty batch returns without a launch.
- `op_tests/test_flydsl_linear_attention.py`: gfx942 cases against a torch reference (L2 norm with the kernel's `1e-6`), an 8-draft-token case, finite outputs, z and states (an unwritten NaN-sentinel element fails), outputs (rtol 2e-2, atol 1e-4; |o| has a median of ~0.003) and states (1e-4) with every element within 4x the tolerance (a skipped or wrong update is off by the size of the update; a negative control that skips one row of one state update fails) and at most 0.1% beyond the tolerance itself (fp32 rounding, which at batch 128 puts up to 2.5e-4 error into a few heads), bit-exact assertions for copied values, pad rows, the read-only state and cache rows of no live request (not only the mismatch ratio), probe and rejection cases (host-side tensors, per-stream counters, undersized or empty buffers, rank-0 projections, no unit-stride axis, rows past 2 GiB, too many draft tokens, empty batch). `main()`, which CI runs, first runs these cases through pytest and fails on a miss, then prints the gfx942 summary table.

Existing ops and dispatch are not changed.

## Performance

MI308X (gfx942, 80 CU), FlyDSL 0.5.3. Qwen3.8 shapes: TP2 `H/HV = 8/24`, TP4 `4/12`, `K = V = 128`, fp32 state, verify `T = 4`. Median kernel time over 100 calls (torch profiler). A 512 MB write evicts L2 and MALL before each call, as the other layers of a model do; 2 runs agree within 0.5 us.
Before = `causal_conv1d_update_sglang_flydsl` + `flydsl_gdr_decode` / `flydsl_gdr_mtp_sglang(disable_state_update=True)`. The before path also gets a contiguous `qkv`, `a` and `b` for free (no unpack or z copy is timed).

| Hardware | Workload/configuration | Before | After | Change |
|----------|------------------------|--------|-------|--------|
| MI308X | decode TP2 batch 8 | 32.2 us | 21.2 us | -34% |
| MI308X | decode TP2 batch 12 | 39.6 us | 28.9 us | -27% |
| MI308X | decode TP2 batch 32 | 72.2 us | 53.8 us | -25% |
| MI308X | decode TP4 batch 8 | 21.7 us | 15.2 us | -30% |
| MI308X | decode TP4 batch 12 | 25.2 us | 16.0 us | -37% |
| MI308X | decode TP4 batch 32 | 47.2 us | 34.3 us | -27% |
| MI308X | verify TP2 batch 8 | 48.4 us | 43.4 us | -10% |
| MI308X | verify TP2 batch 12 | 66.8 us | 60.0 us | -10% |
| MI308X | verify TP2 batch 32 | 147.0 us | 131.6 us | -10% |
| MI308X | verify TP4 batch 8 | 37.6 us | 31.4 us | -16% |
| MI308X | verify TP4 batch 12 | 40.6 us | 33.2 us | -18% |
| MI308X | verify TP4 batch 32 | 83.7 us | 70.0 us | -16% |

Hot cache (`COLD=0`: the same call repeated, its state still in cache): decode stays 13-19% faster, but verify is slower at TP2 batch 12 (+4%), TP2 batch 32 (+22%, 85.4 -> 103.8 us) and TP4 batch 32 (+2%). The likely cause is the `nt` policy on the state loads and stores, which does not keep the state in cache for a repeated call; an `nt`-off hot-cache run has not been done. In a model, each layer's state is cold when its call starts.

Resources (final ISA): decode 142 VGPR, verify 160 VGPR (3 waves/SIMD), 0 scratch.

<details><summary>Reproducer (before/after; <code>COLD=0</code> for hot cache)</summary>

```python
import os

import torch
from torch.profiler import ProfilerActivity, profile
from aiter.ops.flydsl.gdn_decode import (
    fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl as fdec,
    fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl as fver,
)
from aiter.ops.flydsl.causal_conv1d_update_kernels import causal_conv1d_update_sglang_flydsl as conv
from aiter.ops.flydsl.linear_attention_kernels import flydsl_gdr_decode, flydsl_gdr_mtp_sglang

D, T, dev = 128, 4, "cuda"
g = lambda *s: torch.randn(*s, dtype=torch.float32, device=dev).to(torch.bfloat16)


COLD = os.environ.get("COLD", "1") == "1"
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)


def kernel_us(fn, n=100):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(n):
            if COLD:
                flush.zero_()  # evict L2 / MALL, as the other layers do in a model
            torch.cuda._sleep(10000)
            fn()
        torch.cuda.synchronize()
    t = {}
    for e in p.events():
        if e.device_type.name == "CUDA" and any(k in e.name for k in ("gdn_", "gdr_", "update_kernel")):
            t.setdefault(e.name, []).append(e.device_time)
    return sum(sorted(v)[len(v) // 2] for v in t.values())  # median per kernel


for tp in (2, 4):
    H, HV = 16 // tp, 48 // tp
    C = 2 * H * D + HV * D
    for B in (8, 12, 32):
        w, A, dt = g(C, 4) * 0.5, torch.rand(HV, device=dev), g(HV)
        idx = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
        st, cs = torch.randn(64, HV, D, D, device=dev) * 0.1, g(64, C, 3)
        # decode
        qkvz, ba = g(B, C + HV * D), g(B, 2 * HV)
        mixed, a, b = qkvz[:, :C].contiguous(), ba[:, HV:].reshape(B, 1, HV).contiguous(), ba[:, :HV].reshape(B, 1, HV).contiguous()
        out, z = torch.empty(B, 1, HV, D, dtype=torch.bfloat16, device=dev), torch.empty(B, HV, D, dtype=torch.bfloat16, device=dev)

        def before():
            q, k, v = conv(mixed, cs, w, None, "silu", conv_state_indices=idx).split([H * D, H * D, HV * D], -1)
            flydsl_gdr_decode(q.view(B, 1, H, D), k.view(B, 1, H, D), v.view(B, 1, HV, D), a, b, dt, A, idx, st, out, True, False)

        print(f"decode TP{tp} B={B}", round(kernel_us(before), 1), round(kernel_us(lambda: fdec(qkvz, ba, cs, w, A, dt, D**-0.5, st, out, idx, H, z_out=z)), 1))
        # verify
        qkvz, ba = g(B * T, C + HV * D), g(B * T, 2 * HV)
        mixed = qkvz[:, :C].contiguous().view(B, T, C)
        a, b = ba[:, HV:].contiguous().view(B, T, HV), ba[:, :HV].contiguous().view(B, T, HV)
        rows = torch.arange(B, dtype=torch.int32, device=dev)
        ist, win = torch.zeros(B, T, HV, D, D, device=dev), torch.zeros(B, T, C, 3, dtype=torch.bfloat16, device=dev)
        out, z = torch.empty(B * T, HV, D, dtype=torch.bfloat16, device=dev), torch.empty(B * T, HV, D, dtype=torch.bfloat16, device=dev)

        def before():
            m = conv(mixed.transpose(1, 2), cs, w, None, "silu", conv_state_indices=idx, intermediate_conv_window=win, intermediate_state_indices=rows)
            q, k, v = m.transpose(1, 2).split([H * D, H * D, HV * D], -1)
            flydsl_gdr_mtp_sglang(q.reshape(B, T, H, D), k.reshape(B, T, H, D), v.reshape(B, T, HV, D), a, b, dt, A, st, out.view(B, T, HV, D), idx, ist, rows, disable_state_update=True, use_qk_l2norm=True)

        print(f"verify TP{tp} B={B}", round(kernel_us(before), 1), round(kernel_us(lambda: fver(qkvz, ba, cs, w, A, dt, D**-0.5, st, out, idx, ist, rows, win, H, T, z)), 1))
```

</details>

## Testing

- [x] Unit tests added or updated
- [x] Performance benchmarks run
- [ ] Tested on MI250X
- [x] Tested on MI300X (MI308X, gfx942)

## Documentation

- [x] Docstrings updated
- [ ] User guide updated
- [ ] Performance guide updated
- [x] No documentation change is needed, with the reason stated below

New opt-in op; the module and kernel docstrings describe the contract. No user-guide entry exists for the GDN FlyDSL ops.

## Dependencies

- [x] No new third-party dependencies added
- [ ] New dependencies are listed and justified below

## Breaking Changes

None.

## PR Self-Review

### Reviewed revision

cf4043c

### Behavior and intent

New opt-in ops only; no existing path changes, and no existing module imports the new one. On gfx942 with an fp32 SSM state, one launch replaces the conv update plus the recurrence for decode and for chain MTP verify. The conv output stays in registers and LDS, and verify reads the state once for all T steps. `gdn_fused_decode_supported()` returns False in each of these cases, so callers keep their current path there:
- any arch other than gfx942;
- any head count other than Qwen3.8's (for example Qwen3-Next 8/16);
- the interleaved layout;
- other head sizes, dtypes or conv widths.

### Validation and unverified scope

On MI308X (gfx942, 80 CU), FlyDSL 0.5.3:
- `pytest op_tests/test_flydsl_linear_attention.py`: 54 passed, 21 skipped (the gfx950-only cases).
- `python op_tests/test_flydsl_linear_attention.py`: the summary table shows err 0 for every gfx942 row.
- Conv states, conv windows and z are bit-identical to the reference; states are within 1e-4. The verify SSM state is checked read-only, and pad rows are checked to be zero against a NaN-filled output.
- A cross-device call (cuda:0, then cuda:1, in one process) gives bit-identical results.
- With no visible GPU, importing the module changes no environment variable, allocates nothing, and the probe returns False.

Unverified:
- 304-CU gfx942 (MI300X, MI325X): correctness is arch-generic, but performance is not measured there.
- Tree MTP (topk > 1) is not supported; the wrapper takes chain verify only.
- The arrival counters come from aiter's `capture_scoped_cache` + `persistent_alloc` (as `_fused_splitk_semaphore` and the other semaphores): one zeroed buffer per (device, stream, graph capture, power-of-two size). Launches on two streams do not share counters, and a buffer first built inside a capture belongs to that graph.

### PR-specific question

Each new case fails without this PR because these ops do not exist before it. In this file, the existing gfx942 coverage is `flydsl_gdr_decode`, the recurrence only, and it takes conv outputs. `test_flydsl_gdn_fused_matches_reference` checks what is new here:
- the in-place conv-state shift and the last-reader write-back of the shared q/k channels (atol 0);
- the per-step intermediate states and conv windows of verify, with the SSM state read-only;
- zero output and no cache write for pad rows.

These checks run for Qwen3.8 TP1/TP2/TP4 heads, batch 1/8/32 and 1/2/4 tokens. `test_gdn_fused_decode_supported_rejects_bf16_state` checks that the support probe refuses a bf16 state. `test_gdn_fused_rejects_non_qwen38_heads` checks that the probe and the op refuse other head counts (Qwen3-Next 8/16). `test_gdn_fused_rejects_other_arch` makes `get_gfx_runtime()` report gfx950 and checks that the probe and both ops refuse. In addition, `test_gdn_fused_rejects_interleaved_qkvz_layout` that the probe, the decode op and the verify op all refuse the Qwen3-Next layout (a `ValueError`, so `python -O` keeps the check).

### Changed op tests

`op_tests/test_flydsl_linear_attention.py`: adds `test_flydsl_gdn_fused` (a `@benchmark` case with a torch reference), its pytest parametrization, an 8-draft-token case and six probe/rejection tests. On gfx942, `main()` runs the `gdn_fused` pytest cases (CI runs the file as a script) and then a summary table. Existing cases are unchanged. gfx942 CI runs these only with the `ci:mi300x` label.
