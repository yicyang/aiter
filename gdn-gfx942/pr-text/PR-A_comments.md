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
  - reads those rules with `resolve_config_dir` + `load_config_json` (`_opt_vk_shape_tiles`);
  - `chunk_fwd_o_opt_vk` launches the rule tile when `(H, Hg, K, V, BT)` matches a rule exactly and autotuning is off. It uses the same `@triton.jit` kernel under the same `@triton.heuristics`, without the autotuner, so there is no tuning bookkeeping and no autotuning log on any Triton version.
  - Every other shape, every shape on a device without rules, and every shape with `GATED_DELTA_RULE_TRITON_AUTOTUNE=1` launch the autotuned kernel. Without autotuning its candidate list is unchanged (one config); with `GATED_DELTA_RULE_TRITON_AUTOTUNE=1` the published tiles are added to the 36 candidates. `Hg` joins the autotune key, so a tuned choice is per `(H, Hg)` like the rules.
- `configs/AGENTS.md`: documents the exact-shape rules of this entry.
- `tuned_config_utils.py`: `triton_config_from_entry()` turns a published entry into a `triton.Config`; `get_tuned_kernel_config()` and the rule loader both use it.
- New `op_tests/triton_tests/gated_delta_net/test_chunk_o_opt_vk_tiles.py`: the published rules (only the 4 Qwen3.8 shapes on the 80-CU gfx942 tree, none on the 304-CU or plain tree) and the exact-shape match (other `Hg`, Qwen3-Next, other `BT` and autotuning get no tile). On a device with rules it calls the public `chunk_gated_delta_rule_opt_vk` and records the launcher used: the 4 Qwen3.8 head pairs launch the tile, with output and final state bit-identical to the autotuned kernel's; Qwen3-Next and an other-`Hg` shape launch the autotuned kernel; no autotuning log is printed with an empty tuning cache (CI fails on that log).

## Performance

MI308X (gfx942, 80 CU), Qwen3.8 prefill, `K = V = 128`, `BT = 64`, bf16. `triton.testing.do_bench`, minimum of 2 runs. Before = the current default (`32/32`, 2 warps, 2 stages); after = the published tile.

| Hardware | Workload/configuration | Before | After | Change |
|----------|------------------------|--------|-------|--------|
| MI308X | Qwen3.8 TP2 (H=24, Hg=8), 1 seq x 12000 tokens | 731 us | 350 us | -52% |
| MI308X | Qwen3.8 TP2 (H=24, Hg=8), 12000 + 4384 tokens | 990 us | 468 us | -53% |
| MI308X | Qwen3.8 TP4 (H=12, Hg=4), 1 seq x 12000 tokens | 370 us | 184 us | -50% |
| MI308X | Qwen3.8 TP4 (H=12, Hg=4), 12000 + 4384 tokens | 495 us | 238 us | -52% |

- The output is bit-identical to the current default for these shapes. A sweep over Qwen3.8 TP1/2/4/8 and 7 sequence mixes was bit-identical in all 28 cases.
- Tile (BK/BV/num_warps/num_stages) launched per shape (recorded at the launch by the test above; `CU_NUM=304`: no rules, so the autotuned kernel):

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

5ff916d

### Behavior and intent

Only the launch tile of `chunk_fwd_kernel_o_opt_vk` changes. It changes only for the 4 exact Qwen3.8 shapes, and only on gfx942 parts with 80 CUs. The computation is the same, and the output is bit-identical. Before this change, those shapes ran the first autotune candidate, which is about 2x slower there. Other models (for example Qwen3-Next), other head counts and other devices keep the first candidate.

### Validation and unverified scope

On MI308X:
- `pytest op_tests/triton_tests/gated_delta_net/test_chunk_o_opt_vk_tiles.py`: 12 passed.
- `test_chunk_opt_vk_indice[...hip]` fails intermittently, on `rocm-main` too, in the HIP `v_new` path.
- `pytest op_tests/test_gated_delta_rule.py op_tests/triton_tests/gated_delta_net/ op_tests/triton_tests/kimi_delta_attn/` (KDA uses `get_tuned_kernel_config`): 430 passed, 186 skipped, 0 failed.
- With `GATED_DELTA_RULE_TRITON_AUTOTUNE=1`, the kernel tunes 37 candidates (36 + the published tile); the fixed-tile launch is not used.
- Timed again through the new launch path (TP2 / TP4, 12000 tokens): 723 -> 340 us and 362 -> 179 us, as in the table.

Unverified: Qwen3.8 TP8 (`H=6, Hg=2`) is in the rules and was bit-identical in the sweep, but it is not in the timing table above.

### PR-specific question

The only consumer is `chunk_fwd_o_opt_vk`.
- On an 80-CU gfx942 part, it looks up `(H, Hg, K, V, BT)` of the launch in the 4 Qwen3.8 rules and launches the rule tile only on an exact match with autotuning off. Every other shape launches the autotuned kernel, whose first candidate is the previous default.
- On any other device, `resolve_config_dir` finds no `gated_delta_rule` rules (no other tree has them), so every shape launches the autotuned kernel as before.
- No other code reads the `gated_delta_rule` config family. The other GDN kernels use `GATED_DELTA_RULE` only as their autotune env prefix.
- The table above shows Qwen3-Next and an `H=24, Hg=12` shape keeping `32/32/2/2` on MI308X, and every shape keeping it with `CU_NUM=304`.

### Changed op tests

`op_tests/triton_tests/gated_delta_net/test_chunk_o_opt_vk_tiles.py` (new) covers the selection this PR adds, which no existing test checks: the existing GDN tests check results, and the tile does not change them (bit-identical). Without this PR the file fails: `_opt_vk_shape_tiles`, `_opt_vk_published_tile` and the tile launcher do not exist. The launch cases (7 shapes, 256 tokens, through the public op) skip on devices without published tiles.
