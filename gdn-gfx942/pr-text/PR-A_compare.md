# PR-A compare

- Open PR: https://github.com/ROCm/aiter/pull/8791 (draft; pushing the branch updates it)
- Compare: https://github.com/ROCm/aiter/compare/main...yicyang:aiter:gdn-chunk-o-gfx942
- Head branch: `yicyang:gdn-chunk-o-gfx942` @ `86a5b5d` (signed off; main merged in)
- Base: `ROCm/aiter:main` @ `607b87792` (merge base)
- Title: `[Triton/Gluon] [gfx942] GDN chunk_o opt_vk: tile for Qwen3.8 shapes on 80-CU parts`
- Labels: `Triton/Gluon` and `ci:triton-300x` (required by `aiter/ops/triton/README.md` rule 26 for gfx942 Triton configs)
- Description: paste `PR-A_comments.md` as the PR body.

## Scope

Only the 4 exact Qwen3.8 shapes ((H, Hg) = (48,16), (24,8), (12,4), (6,2); K = V = 128; BT = 64) on 80-CU gfx942 (MI308X) get the new tile, through "dispatch" rules in `configs/gfx942/80cu/` and an `early_config_prune`. Every other shape (e.g. Qwen3-Next), head count and device keeps the previous default. Output is bit-identical.

## Files changed

```
 .../triton/_triton_kernels/gated_delta_net/prefill/chunk_o.py   |  78 +++++++++++--
 aiter/ops/triton/configs/AGENTS.md                              |   7 +-
 .../gfx942/80cu/triton/attention/gated_delta_rule/DEFAULT.json  |  58 ++++++++++
 .../triton_tests/gated_delta_net/test_chunk_o_opt_vk_tiles.py   | 166 ++++++++++++++++++++++++++++
 4 files changed, 300 insertions(+), 9 deletions(-)
```
