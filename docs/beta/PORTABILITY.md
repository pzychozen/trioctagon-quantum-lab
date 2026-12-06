# Readout portability repair

The frozen research used ridge regression through normal equations. The largest
regularized normal-matrix condition number across 216 saved fits is approximately
49.75 million. Independent augmented-system SVD refits differ from saved weights
by up to 1.191e-7 even on the same Windows machine. The original normal-equation
solver reproduces the frozen Windows weights exactly. Coefficient vectors are
therefore a poor standalone cross-platform acceptance criterion.

New refits solve the same ridge objective with an augmented least-squares SVD,
avoiding explicit normal equations. Train/validation/test separation, 1e-10
feature quantization, the training-only 1e-8 standard-deviation floor, unpenalized
intercept, three regularizations, validation tie-breaking and `score >= 0` remain
unchanged. No frozen weights, scores, scientific findings or archives were edited.

The verification categories are deliberately separate:

| Category | Check |
|---|---|
| Frozen artifacts | Exact SHA-256 against the release manifest |
| Reconstruction | Stored mean/scale/weights reconstruct stored scores; retained decision rule |
| Independent refit | SVD solve, scaled stationarity residual, condition number, strict 1e-10 coefficient comparison reported separately |
| Predictions | Every held-out and non-held-out prediction agrees exactly |
| Model selection | Selected regularization agrees exactly |
| Scientific metrics | Accuracy, validation accuracy, grouped confidence interval and sample counts agree |

The stationarity threshold is 64 times machine epsilon times the largest design
dimension, applied to `||Aw-b||/(||A|| ||w||+||b||)`. This is a dimension-scaled
backward-error check; it is not a blanket relaxed coefficient tolerance or a
claim of exact arithmetic. Strict coefficient comparison failures remain visible.
The supported coefficient-bit-reproduction scope is the original Windows normal
equation environment. Cross-platform coefficient equality is not promised.

All 216 Windows SVD refits retained identical predictions, regularization and
reported metrics. The frozen score audit has 2,304 exact zeros and no nonzero
scores within 1e-8 of the decision threshold. Exact ties retain the existing
class-one decision rule; this does not guarantee robustness on future datasets.

Twenty-seven small public fixtures cover all nine readout families and all three
stages, selecting the largest observed coefficient discrepancy per stage/family.
They contain synthetic feature matrices, splits, labels and frozen readouts,
without private trajectory archives. Run `python tests/beta_portability.py`.
See `verification/beta/CONDITIONING_AUDIT.json`, `data/readout_fixtures/INDEX.json`
and [platform verification](VERIFICATION.md) for measured scope.
