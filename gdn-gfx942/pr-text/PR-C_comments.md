## Summary

Adds a FlyDSL GDN prefill front end for gfx942. One kernel reads the Qwen3.5/3.8 in_proj rows and returns conv'd, split and L2-normalised q/k/v. It replaces a causal-conv split launch and two l2norm launches and is 36-40% faster than that path at Qwen3.8 TP1/TP2 (28-40% on ragged batches; about 7% slower only for batches of hundreds of 1-token sequences). Nothing dispatches to it by default. Callers opt in through `gdn_prefill_front_supported()`, which accepts only gfx942 and the Qwen3.8 TP1/TP2 head counts, shapes and layout; every other model and TP size keeps its current path.

![Prefill front: conv split + two l2norm launches fused into one](https://raw.githubusercontent.com/yicyang/aiter/a463d2298c85c059de796939066c90f4c94ed77d/gdn-gfx942/pr-c-gdn-prefill-front-fusion.png)

## Motivation

Before the chunked delta rule, the GDN prefill runs a causal conv1d split (conv + SiLU + q/k/v split) and then an L2 norm on q and on k. The conv output goes to HBM and is read back by the two l2norm launches.

The model passes the in_proj rows as a channel-last view (`qkvz[:, :conv_dim].t()`). Of the existing split-conv backends, HIP is the one validated on that layout (see the benchmark comment in `op_tests/test_causal_conv1d_prefill_split_qkv.py`). The FlyDSL backend reads channel-first `x` only.

## Changes

- `aiter/ops/flydsl/gdn_prefill.py` (new)
  - `flydsl_gdn_prefill_front(qkvz, conv_weight, conv_state, cache_indices, has_initial_state, query_start_loc, num_k_heads, num_v_heads, metadata=None)` returns q, k `[1, T, H, 128]` (L2-normalised) and v `[1, T, HV, 128]`, and updates the conv state in place. Pass q/k to the chunked delta rule with `use_qk_l2norm_in_kernel=False`. `metadata` is the batch's `build_causal_conv_prefill_metadata` (the same object the HIP split conv takes), with `CHUNK_TOKENS` (128) in its `block_sizes`; without it the op builds one (a device-to-host copy of the sequence lengths).
  - `gdn_prefill_front_supported()` is True only on gfx942 (`get_gfx_runtime()`) with:
    - the Qwen3.8 per-rank head counts `(num_k_heads, num_v_heads)` of `(16, 48)` or `(8, 24)` (TP1/TP2);
    - the flat `[q|k|v|z]` layout;
    - bf16 activations, weights and state;
    - 128-wide heads and width-4 conv;
    - a `[slots, conv_dim, 3]` state pool;
    - 16-byte aligned rows;
    - 16-byte aligned slot stride;
    - less than 2 GiB of `qkvz` (to the end of its last row) and of the `v` output (32-bit buffer offsets);
    - conv state slots that do not overlap (slot stride >= `conv_dim * 3`);
    - all tensors on the same GPU.
  - `has_initial_state` may be bool, uint8, int32 or int64. Bool/uint8 (what SGLang passes) is read as bytes by the kernel, so there is no conversion launch; int64 is converted to int32.
  - At most 65535 chunks of 128 tokens in the batch (the grid y limit); more raise `ValueError`.
  - `qkvz_layout` is a required keyword (no default, as in the fused decode ops; other aiter ops default it to `"interleaved"`). `"interleaved"` (Qwen3-Next) has the same shapes but another element order: the probe returns False and the op raises `ValueError`.
- `aiter/ops/flydsl/kernels/gdn/prefill_front.py` (new, in the GDN kernel folder `kernels/gdn/`, whose `__init__.py` is identical in the fused decode PR): one workgroup per (head, 128-token chunk); the chunks of all sequences are flattened (`sequence_ids` / `chunk_ids` of the metadata, checked and made contiguous by the op), so a ragged batch launches no empty workgroups. Heads vary fastest in the grid. A token group past the end of its sequence skips the conv.
  - Each thread loads 16-byte vectors of 8 channels for 8 tokens plus the 3-token causal halo.
  - The per-token L2 norm (q/k heads only; v heads skip it) is a 16-lane DPP all-reduce, so there is no LDS.
  - Numerics follow the HIP split conv it replaces: fp32 multiply-add over the 4 taps (products are not rounded to bf16), SiLU, then one round-to-nearest-even to bf16 (the HIP kernel truncates).
  - The chunk-0 workgroup of a sequence writes the last 3 raw inputs back to its conv state slot.
- `op_tests/test_causal_conv1d_prefill_split_qkv.py`: gfx942 cases against the file's `torch_reference` plus an fp32 L2 norm, a pad-slot case, a ragged batch (one long and 32 short sequences) against the reference with and without prebuilt metadata, rejection cases for TP4 rows, the interleaved layout, a host-side state, overlapping slots and `has_initial_state` of another rank or dtype (it must be 1-D bool/int32/int64); mixed per-sequence flags are also checked against the reference. `main()`, which CI runs, first runs these cases through pytest and fails on a miss; its gfx942 summary table asserts each candidate matches the reference before timing it, and passes the HIP path a prefill metadata built once outside the timed calls (as the existing benchmark in this file does).

Existing ops and dispatch are not changed.

## Performance

MI308X (gfx942, 80 CU), FlyDSL 0.5.3, Qwen3.8 shapes (TP2 `H/HV = 8/24`, TP1 `16/48`), every other sequence continues from a conv state. Median kernel time over 20 calls after 5 warm-up calls (torch profiler; the reproducer below is the script that produced the table), same process for both paths, 2 runs on an idle GPU (after one warm-up shape). Each cell is the mean of the 2 runs (they agree within 1.2%). A 512 MB write evicts L2 and MALL before each call.

Before = HIP `causal_conv1d_split_qkv_hip_fn` on the channel-last view (the backend validated on that layout) + `l2norm_fwd` on q and on k. Both paths get the same prefill metadata, built once outside the timed calls, and a bool `has_initial_state`.

| Hardware | Workload/configuration | Before | After | Change |
|----------|------------------------|--------|-------|--------|
| MI308X | TP2, 1 x 12000 tokens | 323.1 us | 195.3 us | -40% |
| MI308X | TP2, 12000 + 4384 tokens | 439.5 us | 263.3 us | -40% |
| MI308X | TP2, 8 x 1000 tokens | 223.1 us | 137.6 us | -38% |
| MI308X | TP2, 8192 + 63 x 128 tokens (ragged) | 437.1 us | 264.4 us | -40% |
| MI308X | TP2, 12000 + 64 x 1 tokens (ragged) | 337.9 us | 242.6 us | -28% |
| MI308X | TP2, 12000 + 300 x 1 tokens (ragged) | 383.3 us | 409.0 us | +7% |
| MI308X | TP1, 1 x 12000 tokens | 599.5 us | 375.9 us | -37% |
| MI308X | TP1, 8192 + 63 x 128 tokens (ragged) | 787.4 us | 507.7 us | -36% |

- Ragged batches: the grid has one row per real 128-token chunk. Before this revision it was (heads, longest sequence's chunks, sequences): 12000 + 64 x 1 tokens took 708 us and 8192 + 63 x 128 took 544 us. A batch dominated by hundreds of 1-token sequences is still about 7% slower than the HIP path: each such sequence costs a whole workgroup per head.
- V heads (24 of the 40 workgroups per chunk at TP2) skip the L2 norm through a uniform branch. An ATT trace showed the kernel is VALU-bound (76% of the latency). Compared with computing the norm and multiplying by 1, this branch is 10-12% faster and bit-identical.
- Error against an fp32 reference (fp32 conv and L2 norm, no rounding), TP2 1 x 2048: mean / max abs error of q is 1.07e-4 / 3.53e-3 here vs 1.09e-4 / 3.68e-3 for the HIP path, and of v 5.4e-4 / 2.3e-2 vs 1.1e-3 / 4.0e-2. TP1 and multi-sequence batches give the same ratios.
- Placement (measured on the previous revision, which rounded each product to bf16 and was 14% slower):
  - `qkvz` at 16 base addresses with q/k/v allocated by the op: TP2 8 x 1000 runs at 156.6-160.5 us at 15 of 16 bases, vs 207-216 us for the HIP conv alone. The 16th base was the first call of the process.
  - Single sequences (TP2 1 x 12000, 4 bases x 8 fixed q/k/v offsets): the change before vs after the v-head skip is 254 us vs 226-229 us, stable at every pair.
  - Multi-sequence batches with q/k/v at fixed offsets from `qkvz`: about half of the TP2 8 x 1000 pairs ran at ~248 us. The HIP path + l2norm vs that is 237 us vs 248 us, +5%.
  - Qwen3.8 TP4 (8 KiB rows) shows the same two levels more often, so the probe leaves it out.
- Against the Triton split conv (`causal_conv1d_split_qkv_triton_fn`) + l2norm on the same view, the previous revision was 46% to 59% faster.
- The `main()` table times with a warm cache and rotated arguments, so its numbers differ from the table above.

Resources (final ISA): 148 VGPR, 0 scratch.

<details><summary>Reproducer (cold cache)</summary>

```python
import itertools

import torch
from torch.profiler import ProfilerActivity, profile
from aiter.ops.causal_conv1d_fwd_split_qkv import causal_conv1d_split_qkv_hip_fn
from aiter.ops.flydsl.gdn_prefill import flydsl_gdn_prefill_front
from aiter.ops.prefill_batch_metadata import build_causal_conv_prefill_metadata
from aiter.ops.triton._triton_kernels.gated_delta_net.utils.l2norm import l2norm_fwd

D, dev = 128, "cuda"
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)


def kernel_us(fn, reset, n=20):
    for _ in range(5):
        reset(); fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(n):
            flush.zero_()  # evict L2 / MALL
            torch.cuda._sleep(20000)
            fn()
        torch.cuda.synchronize()
    t = {}
    for e in p.events():
        if e.device_type.name == "CUDA" and any(k in e.name for k in ("gdn_prefill_front", "conv1d_split", "l2norm")):
            t.setdefault(e.name, []).append(e.device_time)
    return round(sum(sorted(v)[len(v) // 2] * len(v) / n for v in t.values()), 1)


cases = [(2, [4096]),  # warm-up shape, not in the table
         (2, [12000]), (2, [12000, 4384]), (2, [1000] * 8), (2, [8192] + [128] * 63),
         (2, [12000] + [1] * 64), (2, [12000] + [1] * 300), (1, [12000]), (1, [8192] + [128] * 63)]
for tp, lens in cases:
    H, HV = 16 // tp, 48 // tp
    C = (2 * H + HV) * D
    T, N = sum(lens), len(lens)
    g = lambda *s: torch.randn(*s, dtype=torch.float32, device=dev).to(torch.bfloat16)
    qkvz, w, cs0 = g(T, C + HV * D), g(C, 4) * 0.5, g(N + 2, C, 3)
    cu = torch.tensor([0] + list(itertools.accumulate(lens)), dtype=torch.int32, device=dev)
    idx = torch.arange(1, N + 1, dtype=torch.int32, device=dev)
    hi = torch.arange(N, device=dev) % 2 == 1
    cs = cs0.clone()
    reset = lambda: cs.copy_(cs0)
    # one metadata per batch, built outside the timed calls, shared by both paths
    md = build_causal_conv_prefill_metadata(lens, query_start_loc=cu, block_sizes=(8, 16, 32, 64, 128))

    def before():
        q, k, v = causal_conv1d_split_qkv_hip_fn(
            x=qkvz[:, :C].t(), weight=w, bias=None, conv_states=cs, query_start_loc=cu,
            k_dim=H * D, v_dim=HV * D, cache_indices=idx, has_initial_state=hi, activation="silu",
            metadata=md)
        return l2norm_fwd(q.view(1, T, H, D)), l2norm_fwd(k.view(1, T, H, D)), v

    after = lambda: flydsl_gdn_prefill_front(qkvz, w, cs, idx, hi, cu, H, HV, md, qkvz_layout="flat")
    name = f"{lens[0]} + {len(lens) - 1} x {lens[-1]}" if len(lens) > 2 else str(lens)
    print(f"TP{tp} {name}: before {kernel_us(before, reset)}  after {kernel_us(after, reset)}")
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

New opt-in op; the module and kernel docstrings describe the contract.

## Dependencies

- [x] No new third-party dependencies added
- [ ] New dependencies are listed and justified below

## Breaking Changes

None.

## PR Self-Review

### Reviewed revision

21e0244

### Behavior and intent

New opt-in op only; no existing path changes, and no existing module imports the new one. On gfx942, one launch replaces the causal conv split plus two l2norm launches of the GDN prefill. The L2 norm is applied to the conv output in registers, so the conv output is not written to HBM and read back twice. `gdn_prefill_front_supported()` returns False on every other arch, on the interleaved Qwen3-Next layout and on other head sizes, dtypes, conv widths or layouts, so callers keep their current path there.

### Validation and unverified scope

On MI308X (gfx942, 80 CU), FlyDSL 0.5.3:
- `pytest op_tests/test_causal_conv1d_prefill_split_qkv.py`: 88 passed (58 existing, 30 new).
- New cases cover 5 sequence layouts, including sequences shorter than the conv width, with and without initial state, for TP2 and TP1 heads. The conv state is asserted bit-identical (`torch.equal`) to `torch_reference`; q/k/v are checked with `checkAllclose` (rtol 1e-2, atol 1e-3, no mismatching element; with inputs scaled by 0.1, |v| has a median of ~0.006, so writing v as zeros or a uniform 5% error now fails). A case with taps whose bf16-rounded products cancel checks that the products are summed in fp32 (it fails on a kernel that rounds them).
- `python op_tests/test_causal_conv1d_prefill_split_qkv.py`: the gfx942 summary table shows err 0 for both candidates.

Unverified:
- TP4 (8 KiB rows) and every head count other than Qwen3.8 TP1/TP2 are excluded by the probe. Why the time can double for some `qkvz` / q/k/v placements (TP4; TP2 multi-sequence batches with fixed output offsets) is not known: no counter difference showed up under rocprofv3, which serialises the kernel. ATT of a fast and a slow placement in one process is the next step.
- 304-CU gfx942 (MI300X, MI325X): correctness is arch-generic, but neither tests nor timings ran there.
- Without `metadata` the op copies the sequence lengths to the host once per call; callers pass the batch's metadata (with block size 128) to avoid it.
- Batches of hundreds of 1-token sequences are about 7% slower than the HIP path (see Performance).

### PR-specific question

Each new case fails without this PR because the op does not exist before it. The existing cases in this file check the split conv alone, on channel-first `x` (plus HIP on channel-last). The new cases check what is new here:
- the conv on the channel-last view of the full in_proj rows (with z after v);
- the q/k L2 norm fused into it;
- the conv state written in place from the raw inputs, exact against the reference, including sequences shorter than 3 tokens with and without initial state.

`test_gdn_prefill_front_pad_slot` checks that a sequence with cache index -1 writes no state and leaves the others correct. `test_gdn_prefill_front_rejects_non_qwen38_heads` checks that the probe and the op refuse Qwen3.8 TP4 (4/12) and TP8 (2/6) and Qwen3-Next (8/16, 16/32). `test_gdn_prefill_front_rejects_interleaved_layout` checks that the probe and the op refuse the Qwen3-Next layout (a `ValueError`, so `python -O` keeps the check).

### Changed op tests

`op_tests/test_causal_conv1d_prefill_split_qkv.py`:
- adds `test_gdn_prefill_front_matches_reference` (20 cases), `test_gdn_prefill_front_pad_slot` (2), `test_gdn_prefill_front_rejects_non_qwen38_heads` (4), `test_gdn_prefill_front_rejects_interleaved_layout`, `test_gdn_prefill_front_metadata_and_placement`, `test_gdn_prefill_front_flag_dtypes`, `test_gdn_prefill_front_accumulates_products_in_fp32`, and a `@benchmark` function `test_gdn_prefill_front_benchmark`;
- on gfx942, `main()` runs the `gdn_prefill_front` pytest cases (CI runs the file as a script), then a summary table that asserts each candidate against the reference before timing it.

Existing cases are unchanged. gfx942 CI runs these only with the `ci:mi300x` label.
