# PR-B compare

- Open PR: https://github.com/ROCm/aiter/pull/8792 (draft; pushing the branch updates it)
- Compare: https://github.com/ROCm/aiter/compare/main...yicyang:aiter:gdn-fused-decode-gfx942
- Head branch: `yicyang:gdn-fused-decode-gfx942` @ `cf4043c` (signed off; main merged in)
- Base: `ROCm/aiter:main` @ `a7752f188` (merge base)
- Title: `[FlyDSL] [gfx942] Fused GDN decode and MTP verify with an fp32 SSM state`
- Labels: `ci:mi300x` (required: without it, PR CI runs only gfx950 and skips every new case)
- Description: paste `PR-B_comments.md` as the PR body.

## Scope

New opt-in ops. `gdn_fused_decode_supported()` accepts only gfx942 and the Qwen3.8 per-rank head counts (16/48, 8/24, 4/12), flat `[q|k|v|z]` layout, K = V = 128, conv width 4, bf16 activations, fp32 state. Both ops re-run the probe and raise on a miss, so no other arch, model or head count reaches the kernels. `qkvz_layout="interleaved"` (Qwen3-Next) is rejected. Nothing calls the ops by default.

## Files changed

```
 aiter/ops/flydsl/gdn_decode.py               | 613 ++++++++++++++++++++++++++++++++++++++
 aiter/ops/flydsl/kernels/gdn/__init__.py     |   7 +
 aiter/ops/flydsl/kernels/gdn/decode_fused.py | 433 +++++++++++++++++++++++++++
 aiter/ops/flydsl/kernels/gdn/verify_fused.py | 425 ++++++++++++++++++++++++++
 op_tests/test_flydsl_linear_attention.py     | 760 ++++++++++++++++++++++++++++++++++++++++++++++-
 5 files changed, 2237 insertions(+), 1 deletion(-)
```
