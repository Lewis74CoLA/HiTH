# Predict an unlabeled section

Prepare the input as in [training](training.md), omitting `proteins`, `mask` and `y`. Standard inference rejects these arrays. Use the same encoder versions, channel order, registration policy and scales used for training.

```bash
python -m hith.workflow predict query.npz predictions.npz --checkpoint model.pt
```

The predictor uses each query library size, looks up fitted HVGs by gene ID, applies the saved projections and decodes predictions on the applicable measurement scale. It does not fit new target parameters. Missing required genes stop execution. Output `keys`, `proteins` and `pred` preserve observation and panel identities. A missing prediction is not a measured zero.

If independent labels exist, align the keys and channels and use `python examples/evaluate.py truth.npz predictions.npz`. Report correlations only where defined. A genuinely unmeasured protein has no target-section prediction error estimate. Anchor and sparse-reference analyses use explicit additional measurements and separate [commands](experiments.md).
