## Summary

Publishes a tile for `chunk_fwd_kernel_o_opt_vk` that applies only to the Qwen3.8 GDN shapes on 80-CU gfx942 (MI308X). On those shapes, the prefill `chunk_o` kernel runs about 2x faster and its output is bit-identical. Every other shape, model and device keeps the current default.

![Tile selection: only the exact Qwen3.8 shapes on 80-CU gfx942 get the new tile](https://raw.githubusercontent.com/yicyang/aiter/a463d2298c85c059de796939066c90f4c94ed77d/gdn-gfx942/pr-a-chunk-o-tile-selection.png)

## Motivation

With autotuning off (the default), `chunk_fwd_kernel_o_opt_vk` runs its first autotune candidate. On gfx942 that is `BK=32, BV=32`, 2 warps, 2 stages. For the Qwen3.8 shapes on MI308X, that tile is about 2x slower than `BK=64, BV=128`, 4 warps, 1 stage.

## Changes

- New `configs/gfx942/80cu/triton/attention/gated_delta_rule/DEFAULT.json` (CU tree, see `configs/AGENTS.md`). It holds `"dispatch"` rules for `chunk_fwd_kernel_o_opt_vk`, one per exact Qwen3.8 shape:
  - `(H, Hg)` = `(48, 16)`, `(24, 8)`, `(12, 4)`, `(6, 2)` (TP1/2/4/8);
  - `K = V = 128`, `BT = 64`;
  - each rule: `BK=64, BV=128, num_warps=4, num_stages=1`.
- `chunk_o.py`:
  - reads those rules with `resolve_config_dir` + `load_config_json`;
  - adds the published tiles to the `opt_vk` autotune list;
  - adds an `early_config_prune` (`_opt_vk_select`). Without autotuning, it picks the rule that matches `(H, Hg, K, V, BT)` exactly; for any other shape it picks the first candidate, which is the current default.
  - `Hg` is added to the autotune key, so two shapes that differ only in `Hg` do not share a cached choice.
  - With autotuning off, the autotuner's `do_bench` is a no-op (`_opt_vk_skip_bench`). Triton 3.6/3.7 still benchmark a single pruned config at the first launch of each key; this keeps that launch free of timing runs. Triton 3.8 skips it on its own.
- New `op_tests/triton_tests/gated_delta_net/test_chunk_o_opt_vk_tiles.py`: the published rules (only the 4 Qwen3.8 shapes on the 80-CU gfx942 tree, none on the 304-CU or plain tree), exact-shape selection (other `Hg`, Qwen3-Next, other `BT` get the first candidate), autotuning mode, the `Hg` key, the no-op benchmark (configs read from the kernel and the JSON, not hard-coded). On a device with rules it calls the public `chunk_gated_delta_rule_opt_vk`: for each of the 4 Qwen3.8 head pairs the published tile is launched and the output and final state are bit-identical to the default tile's; Qwen3-Next and an other-`Hg` shape keep the default tile.
- With `GATED_DELTA_RULE_TRITON_AUTOTUNE=1`, all candidates are tuned as before.
- On a device without rules (every arch other than 80-CU gfx942), the autotune list has one config. In that case Triton does not call the prune function, so the behaviour is the current one.

## Performance

MI308X (gfx942, 80 CU), Qwen3.8 prefill, `K = V = 128`, `BT = 64`, bf16. `triton.testing.do_bench`, minimum of 2 runs. Before = the current default (`32/32`, 2 warps, 2 stages); after = the published tile.

| Hardware | Workload/configuration | Before | After | Change |
|----------|------------------------|--------|-------|--------|
| MI308X | Qwen3.8 TP2 (H=24, Hg=8), 1 seq x 12000 tokens | 731 us | 350 us | -52% |
| MI308X | Qwen3.8 TP2 (H=24, Hg=8), 12000 + 4384 tokens | 990 us | 468 us | -53% |
| MI308X | Qwen3.8 TP4 (H=12, Hg=4), 1 seq x 12000 tokens | 370 us | 184 us | -50% |
| MI308X | Qwen3.8 TP4 (H=12, Hg=4), 12000 + 4384 tokens | 495 us | 238 us | -52% |

- The output is bit-identical to the current default for these shapes. A sweep over Qwen3.8 TP1/2/4/8 and 7 sequence mixes was bit-identical in all 28 cases.
- Tile (BK/BV/num_warps/num_stages) selected per shape, printed from the autotuner cache (4096 tokens):

| Device | Qwen3.8 TP1/TP2/TP4 | Qwen3-Next TP1/TP2 (32/16, 16/8) | H=24, Hg=12 |
|---|---|---|---|
| MI308X (80 CU) | 64/128/4/1 | 32/32/2/2 (unchanged) | 32/32/2/2 (unchanged) |
| `CU_NUM=304` (MI300X tree) | 32/32/2/2 (unchanged) | 32/32/2/2 (unchanged) | 32/32/2/2 (unchanged) |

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

The config layout and lookup are documented in `aiter/ops/triton/configs/AGENTS.md`; the new helpers carry docstrings.

## Dependencies

- [x] No new third-party dependencies added
- [ ] New dependencies are listed and justified below

## Breaking Changes

None.

## PR Self-Review

### Reviewed revision

9dde19a

### Behavior and intent

Only the launch tile of `chunk_fwd_kernel_o_opt_vk` changes. It changes only for the 4 exact Qwen3.8 shapes, and only on gfx942 parts with 80 CUs. The computation is the same, and the output is bit-identical. Before this change, those shapes ran the first autotune candidate, which is about 2x slower there. Other models (for example Qwen3-Next), other head counts and other devices keep the first candidate.

### Validation and unverified scope

On MI308X:
- `pytest op_tests/triton_tests/gated_delta_net/test_chunk_o_opt_vk_tiles.py`: 12 passed.
- `pytest op_tests/test_gated_delta_rule.py op_tests/triton_tests/gated_delta_net/` (the GDN tests of the other kernels included): 293 passed, 181 skipped, 0 failed. `test_chunk_opt_vk_indice[...hip]` fails intermittently, on `rocm-main` too, in the HIP `v_new` path.
- The tile picked per shape was printed from the autotuner cache on the device (80 CU) and with `CU_NUM=304`; see the table above.
- With `GATED_DELTA_RULE_TRITON_AUTOTUNE=1`, the kernel tunes 37 candidates (36 + the published tile) and runs.

Unverified: Qwen3.8 TP8 (`H=6, Hg=2`) is in the rules and was bit-identical in the sweep, but it is not in the timing table above.

### PR-specific question

The only consumer is the `opt_vk` autotune list in `chunk_fwd_o_opt_vk`.
- On an 80-CU gfx942 part, `_opt_vk_select` reads `(H, Hg, K, V, BT)` from the launch and returns the rule tile only for an exact match against the 4 Qwen3.8 entries. Everything else gets the first candidate, the previous default. The cache key now includes `Hg`, so a shape with the same `H` but another `Hg` is decided on its own.
- On any other device, `resolve_config_dir` finds no `gated_delta_rule` rules (no other tree has them). The list then has one config, and Triton does not call the prune function.
- No other code reads the `gated_delta_rule` config family. The other GDN kernels use `GATED_DELTA_RULE` only as their autotune env prefix.
- The table above shows Qwen3-Next and an `H=24, Hg=12` shape keeping `32/32/2/2` on MI308X, and every shape keeping it with `CU_NUM=304`.

### Changed op tests

`op_tests/triton_tests/gated_delta_net/test_chunk_o_opt_vk_tiles.py` (new) covers the selection this PR adds, which no existing test checks: the existing GDN tests check results, and the tile does not change them (bit-identical). Without this PR the file fails: `_opt_vk_shape_tiles`, `_opt_vk_select` and `_opt_vk_skip_bench` do not exist and `Hg` is not in the key. The launch cases (7 shapes, 256 tokens, through the public op) skip on devices without published tiles.
