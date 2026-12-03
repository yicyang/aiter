# #8792 replies to xytpai's review (fixed in c376f4f)

## Inline 1 — output tolerance (op_tests/test_flydsl_linear_attention.py)

Agreed, fixed in c376f4f. The output check is now `rtol=2e-2, atol=1e-4` (states stay at 1e-4), and the 4x outer bound follows both. I reran your experiment on MI308X: replacing one (token, v-head) output row with zeros or with the next head's row, over 36 placements in decode and verify, now fails in 36 of 36. The real kernel still passes every case, including `main()`'s batch 128.

## Inline 2 — arrival counter (aiter/ops/flydsl/gdn_decode.py)

Agreed, fixed in c376f4f. `_arrival_counter` now uses `capture_scoped_cache` + `persistent_alloc`, like `_fused_splitk_semaphore`: one zeroed buffer per (device, stream, capture, power-of-two size). Launches on two streams no longer share counters, a first call inside a capture gets that graph's own buffer instead of the assert, and the retired-buffer list is gone. A new test checks the per-stream buffers and their reuse.

## Inline 3 — `qkvz_layout` default

Agreed, fixed in c376f4f. `qkvz_layout` is now a keyword-only argument with no default in `gdn_fused_decode_supported()` and both ops, and the docstring says why (the gfx950 op defaults to "interleaved").

## Inline 4 — size checks as asserts

Agreed, fixed in c376f4f. Every size, layout and dtype check of both ops now raises `ValueError`, and `_check_index` names the argument and reports its dtype and shape (an int64 index tensor is rejected).

## Review summary — caller and size

- Caller: not upstream yet. The SGLang integration will gate on `gdn_fused_decode_supported(..., qkvz_layout="flat")` with its in_proj views; I will link it here when it is open.
- Size: understood. Kernel and test are about 1.4k of the 2.0k lines; if you prefer, I can split verify into a PR stacked on decode.
