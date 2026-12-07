# PR-C compare

- Open PR: https://github.com/ROCm/aiter/pull/8804 (draft; pushing the branch updates it)
- Compare: https://github.com/ROCm/aiter/compare/main...yicyang:aiter:gdn-prefill-front-gfx942
- Head branch: `yicyang:gdn-prefill-front-gfx942` @ `21e0244` (signed off; main merged in)
- Base: `ROCm/aiter:main` @ `ecfa616d8` (merge base)
- Title: `[FlyDSL] [gfx942] GDN prefill front: conv + split + q/k L2 norm in one launch`
- Labels: `ci:mi300x` (required: without it, PR CI runs only gfx950 and skips every new gfx942 case)
- Description: paste `PR-C_comments.md` as the PR body.

## Scope

New opt-in op. `gdn_prefill_front_supported()` accepts only gfx942 and the Qwen3.8 TP1/TP2 per-rank head counts (16/48, 8/24) with flat `[q|k|v|z]` channel-last rows, K = V = 128, conv width 4, bf16, aligned rows and conv-state slots, < 2 GiB `qkvz`; the op re-runs the probe and raises on a miss. TP4, TP8, Qwen3-Next and any other model keep the existing path. Nothing calls the op by default. Independent of PR-A and PR-B (branched from main).

## Files changed

```
 aiter/ops/flydsl/gdn_prefill.py                  | 288 +++++++++++++++++++++++++++
 aiter/ops/flydsl/kernels/gdn/__init__.py         |   7 +
 aiter/ops/flydsl/kernels/gdn/prefill_front.py    | 296 ++++++++++++++++++++++++++++
 op_tests/test_causal_conv1d_prefill_split_qkv.py | 449 ++++++++++++++++++++++++++++++++++++++++++-
 4 files changed, 1039 insertions(+), 1 deletion(-)
```
