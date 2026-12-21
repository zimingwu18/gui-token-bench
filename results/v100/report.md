# ScreenSpot benchmark

Completed pairs: **1272 / 1272** (1272 in pinned test split).

GPU: Tesla V100-SXM2-32GB. Precision: fp16. Attention: eager. Image token cap: 768.

| Metric | Baseline | FastV |
| --- | ---: | ---: |
| Point-in-box hit rate | 11.87% | 13.21% |
| TTFT P50 | 480.5 ms | 464.4 ms |
| TTFT P95 | 864.8 ms | 856.4 ms |
| Complete coordinate P50 | 550.6 ms | 714.0 ms |
| Vision stage P50 | 305.4 ms | 306.1 ms |
| Decoder prefill P50 | 65.1 ms | 41.7 ms |
| Maximum PyTorch allocated memory | 5443.3 MiB | 5443.3 MiB |
| Visual tokens after the cut, P50 | 720.0  | 360.0  |

## Accuracy by group

| Group | N | Baseline | FastV | FastV − baseline (95% CI, pp) |
| --- | ---: | ---: | ---: | ---: |
| all | 1272 | 11.87% | 13.21% | [-0.5, +3.3] |
| kind/icon | 575 | 8.17% | 11.83% | [+0.7, +6.5] |
| kind/text | 697 | 14.92% | 14.35% | [-3.2, +2.1] |
| platform/android | 247 | 9.72% | 11.34% | [-2.4, +6.0] |
| platform/forum | 89 | 10.11% | 12.36% | [-3.3, +7.4] |
| platform/gitlab | 89 | 13.48% | 10.11% | [-10.0, +3.4] |
| platform/ios | 255 | 13.73% | 16.86% | [-1.2, +7.5] |
| platform/macos | 172 | 14.53% | 12.79% | [-8.2, +4.2] |
| platform/shop | 119 | 5.88% | 12.61% | [+0.9, +13.9] |
| platform/tool | 139 | 8.63% | 11.51% | [-2.0, +7.9] |
| platform/windows | 162 | 16.67% | 14.81% | [-7.6, +3.8] |
| smallest_quartile | 318 | 5.03% | 7.86% | [-0.3, +6.2] |

Baseline-only hits: 62. FastV-only hits: 79.
Sample IDs and per-layer traces are available in the JSON outputs.

TTFT starts after image decode and includes input preprocessing and the first token selection. Accuracy intervals use a screenshot-cluster bootstrap. Peak allocated memory includes weights.

## Output validity

- Unpruned: 992/1272 invalid, including 829 empty.
- FastV: 831/1272 invalid, including 675 empty.
- Only 261 pairs emitted a valid point in both arms. Changes in output validity and generated length can affect full-response timing. The confidence intervals for the overall and smallest-quartile hit delta include zero. These data should not be read as evidence that pruning improves localization.

## Diagnostic follow-up

ScreenSpot sample 990 stopped after one token with an empty decoded output in the V100 FP16 unpruned run. A local native Transformers run using CPU FP32 and the same cap of 768 visual positions (720 actual) returned `[0.61, 0.64]`. With the cap set to 256 (252 actual) it returned `[0.59, 0.36]`. These are single-sample checks outside the full paired run. Device and precision changed together, so the checks do not isolate the cause of the baseline failures. A future benchmark should check output validity on a separately held-out pilot under the intended hardware, dtype and resolution before interpreting the full-run quality numbers.
