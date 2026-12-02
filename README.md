# Lattice-MT

**A tabular foundation model for joint multi-target prediction.** Lattice-MT
predicts multiple classification and regression targets from the same feature
table, including both target types in a single call. It shares computation
across targets within each group and learns from labeled rows supplied in context
with frozen pretrained weights.

[Technical report](https://arxiv.org/abs/2612.02229) · [Model card and checkpoint](https://huggingface.co/hachure-ai/Lattice-MT) · [Lattice](https://github.com/hachure-ai/Lattice)

## Installation

Lattice-MT requires Python 3.11 or later and PyTorch 2.7 or later. Install the
PyTorch build for your hardware, then clone and install Lattice-MT.

```bash
git clone https://github.com/hachure-ai/Lattice-MT.git
cd Lattice-MT
python -m pip install .
```

## Quick start

Give `fit` a feature table and a target table for the same labeled rows. Then
pass the feature columns for the query rows. With Hub access, the first `fit`
downloads and caches the default checkpoint. If the checkpoint requires
authentication, sign in with `hf auth login` or set `HF_TOKEN` with read access.

```python
import numpy as np

from lattice_mt import LatticeMT

rng = np.random.default_rng(7)
X = rng.normal(size=(40, 5))
X_context, X_query = X[:32], X[32:]
y_context = np.empty((len(X_context), 2), dtype=object)
y_context[:, 0] = np.where(X_context[:, 0] > 0, "high", "low")
y_context[:, 1] = X_context[:, 1] - X_context[:, 2]

model = LatticeMT(
    target_types=["classification", "regression"],
    target_names=["level", "amount"],
    group_size=2,
).fit(X_context, y_context)

result = model.predict_multi_target(X_query)
print(result.prediction.shape)            # (8, 2)
print(result.target_matrices[0].classes)   # Class labels in probability-column order
print(result.target_matrices[0].values)    # Class probabilities, shape (8, 2)
print(result.target_matrices[1].values)    # Regression point predictions, shape (8, 1)
```

### Input and output

- `target_types` follows the target column order. Pass one string, such as
  `"classification"` or `"regression"`, when all targets have that type. Use an
  object array or a pandas DataFrame for mixed targets.
- Feature DataFrames must use the same column names and order for `fit` and
  `predict`. For NumPy features, use `categorical_indices=[...]` to identify
  categorical feature columns.
- `predict(X_query)` returns a matrix of shape `(n_query, n_targets)` in the
  original target order. Classification columns contain class labels and
  regression columns contain point predictions.
- `predict_multi_target(X_query)` also returns one `TargetMatrix` per target.
  For classification, `classes` gives the order of the probability columns in
  `values`. Regression quantile predictions are available by target name, for
  example `result.quantiles["amount"]`.
- Set `device="cpu"` or `device="cuda:0"` to select the inference device explicitly.

## Target groups

`group_size` caps the number of targets predicted together. The same checkpoint
supports `1`, `2`, `4`, `8` (the package default), and `"all"`. Each of the eight
ensemble members covers every target and partitions the targets into balanced
groups up to the cap. With `1`, each group contains one target. With `"all"`,
each member predicts all targets in one group.

Classification probabilities are aligned to the original class order before
averaging, and regression outputs are averaged on the original target scales.
Set `group_size` at construction or override it for a prediction without fitting
again, for example `model.predict(X_query, group_size=4)`.

## Results

The technical report evaluates the same frozen checkpoint across four group
sizes and selects `group_size=2` on training data. Classification scores are
averaged over 25 multi-dimensional classification (MDC) datasets. Average
relative RMSE (aRRMSE) is reported over 18 multi-target regression (MTR)
datasets. The last two columns show geometric mean times for context setup and
the first prediction over 24 MDC and 18 MTR datasets.
[Technical report, Table 8](https://arxiv.org/html/2612.02229v1#S4.SS3)

| `group_size` | Hamming score ↑ | Macro-F1 ↑ | aRRMSE ↓ | MDC time ↓ | MTR time ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `2` | **83.36%** | 65.87% | **0.5004** | 12.51 s | 6.70 s |
| `4` | 83.26% | **65.94%** | 0.5026 | 8.95 s | 4.69 s |
| `8` | 83.12% | 65.38% | 0.5023 | 6.94 s | 3.95 s |
| `"all"` | 82.89% | 65.03% | 0.5073 | **6.51 s** | **3.82 s** |

## Checkpoint

The Hugging Face repository hosts `lattice-mt.pt`, the 18.0M-parameter FP32
checkpoint used in the technical report. The checkpoint is 72.08 MB and
`config.json` records its filename and SHA-256. The loader reads the manifest
when available and verifies the checkpoint's SHA-256.
[Checkpoint files](https://huggingface.co/hachure-ai/Lattice-MT/tree/main)

- For offline use, pass `model_path="/path/to/lattice-mt.pt"` to `LatticeMT`.
- Pass `revision` to pin a Hub commit or tag. Supply both `repo_id` and
  `revision` to use a mirror with the same checkpoint.
- Use `resolve_recipe(group_size)` to inspect the preset and expected checksum.

## Examples and tests

Run `python examples/01_quickstart.py --checkpoint /path/to/lattice-mt.pt`
or `python examples/02_target_groups.py`. Run the unit tests with
`python -m unittest discover -s tests -v`. Set `LATTICE_MT_TEST_CHECKPOINT` to
an absolute path to `lattice-mt.pt` to include the real-weight CPU test.

## Citation

If you use Lattice-MT, cite the Lattice technical report.
[arXiv:2612.02229](https://arxiv.org/abs/2612.02229)

```bibtex
@article{liu2026lattice,
  title   = {Lattice: From Tabular Foundation Models to General-Purpose Predictive Systems},
  author  = {Liu, Si-Yang and Cai, Hao-Run and Zhu, Yi-Chen and Mao, Wei-Xiang and
             Yu, Guo and Xu, Zhen and Li, Heng-Zhuang and Lai, Guannan and
             Song, Di-Fei and Li, Yu-Sheng and Li, Zi-Rong and Ren, Hong-Lin and
             Sheng, Jin-Hao and Dong, Shao-De and Li, Zhanli and Ji, An-Yang and
             Zhan, De-Chuan and Guo, Lan-Zhe and Jiang, Jun-Peng and Ye, Han-Jia},
  journal = {arXiv preprint arXiv:2612.02229},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.02229}
}
```

## License and acknowledgements

- The Lattice-MT code is licensed under Apache 2.0. Component licenses and
  attribution are listed in the repository. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
- The pretrained checkpoint is distributed under CC BY-NC 4.0.
  [Hugging Face model card](https://huggingface.co/hachure-ai/Lattice-MT)
