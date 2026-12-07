<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/lattice-mt-lockup-dark.svg">
    <img src="docs/lattice-mt-lockup.svg" alt="Lattice-MT" width="500">
  </picture>
</p>

<p align="center">
  <strong>A tabular foundation model for joint multi-target prediction</strong><br>
  Many classification and regression targets, one feature table, one call
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.02229"><img src="https://img.shields.io/badge/arXiv-2612.02229-b31b1b" alt="arXiv 2612.02229"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-1f5b52" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/PyTorch-2.7%2B-1f5b52" alt="PyTorch 2.7+">
  <img src="https://img.shields.io/badge/code-Apache--2.0-1f5b52" alt="Apache-2.0">
  <img src="https://img.shields.io/badge/checkpoint-CC%20BY--NC%204.0-8a6d3b" alt="CC BY-NC 4.0">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.02229"><strong>Paper</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://huggingface.co/hachure-ai/Lattice-MT"><strong>Checkpoint</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;&middot;&nbsp;
  <a href="#api">API</a> &nbsp;&middot;&nbsp;
  <a href="#target-groups">Target groups</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a> &nbsp;&middot;&nbsp;
  <a href="https://github.com/hachure-ai/Lattice">Lattice (single-target)</a>
</p>

Lattice-MT predicts multiple targets from the same feature table in a single
call, mixing classification and regression columns as needed. It shares
computation across targets within each group and learns from the labeled rows
you pass in context, with pretrained weights frozen. No per-target model, no
fine-tuning, no separate preprocessing pipeline.

- **One table, many targets.** `predict(X_query)` returns a `(n_query, n_targets)`
  matrix in the original target order, with labels in classification columns and
  point predictions in regression columns.
- **Shared inference.** Targets are partitioned into balanced groups, and each
  group is predicted together instead of running a separate model per target,
  which the technical report shows substantially reduces inference cost.
- **No training loop.** `fit` prepares the labeled context only; weights are
  never updated.

| Property | Value |
| --- | --- |
| Checkpoint | `lattice-mt.pt`, 18.0M parameters, FP32, 72.08 MB |
| Target types | classification and regression, mixed in one call |
| Target count | any number, partitioned by `group_size` |
| Group sizes | `1`, `2`, `4`, `8` (default), `"all"` |
| Ensemble | eight members, averaged per prediction |
| Learning | in-context, frozen weights |
| Devices | CPU and CUDA |

For single-target classification or regression, use
[Lattice](https://github.com/hachure-ai/Lattice) with `LatticeClassifier` and
`LatticeRegressor`.

## Quick start

### Requirements

Lattice-MT requires Python 3.11 or later and PyTorch 2.7 or later. Install the
PyTorch build for your hardware first, then install the package.

### Installation

```bash
git clone https://github.com/hachure-ai/Lattice-MT.git
cd Lattice-MT
python -m pip install .
```

For a development checkout, install in editable mode instead:

```bash
python -m pip install -e .
```

### Predict two targets in one call

Give `fit` a feature table and a target table for the same labeled rows. Then
pass the feature columns for the query rows.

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

print(result.prediction.shape)             # (8, 2), original target order
print(result.target_matrices[0].classes)   # class labels in probability-column order
print(result.target_matrices[0].values)    # class probabilities, shape (8, 2)
print(result.target_matrices[1].values)    # regression point predictions, shape (8, 1)
print(result.quantiles["amount"].shape)    # quantile curve, shape (8, n_quantiles)
print(result.metadata["group"])            # recipe selected by group_size
```

With Hub access, the first `fit` downloads and caches the default checkpoint.
If the checkpoint requires authentication, sign in with `hf auth login` or set
`HF_TOKEN` with read access.

## Input and output contract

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
  `values`; for regression, `values` is the point prediction and
  `result.quantiles[target_name]` holds the predicted quantile curve on the
  original target scale.
- `result.metadata` records the selected recipe, the ensemble size and the
  checkpoint SHA-256, which is useful for logging and reproducibility.
- Set `device="cpu"` or `device="cuda:0"` to select the inference device
  explicitly.

## API

### `LatticeMT(...)`

| Argument | Default | Description |
| --- | --- | --- |
| `target_types` | required | `"classification"`, `"regression"`, or one entry per target |
| `target_names` | `None` | Names used to key `result.quantiles`; defaults to `target_0`, `target_1`, ... |
| `group_size` | `8` | Targets predicted together: `1`, `2`, `4`, `8` or `"all"` |
| `categorical_indices` | `None` | Categorical feature columns for NumPy input |
| `device` | `None` | `"cpu"`, `"cuda:0"`, or CUDA when available and CPU otherwise |
| `model_path` | `None` | Local checkpoint; skips the Hub download |
| `repo_id`, `revision` | `None` | Hub mirror and pinned commit; set both together |

### Methods

| Method | Returns |
| --- | --- |
| `fit(X, y)` | `self`, with the labeled context prepared and the checkpoint loaded |
| `predict(X, *, group_size=None, query_chunk_size=None)` | `(n_query, n_targets)` matrix of labels and point predictions |
| `predict_multi_target(X, *, group_size=None, query_chunk_size=None)` | `MultiTargetPrediction` with `prediction`, `target_matrices`, `quantiles` and `metadata` |

`group_size` can be overridden per prediction, for example
`model.predict(X_query, group_size=4)`, without fitting again.

Both methods accept a positive integer `query_chunk_size` to set the maximum
number of query rows per chunk for that call. The recipes default to 256.
For example, `model.predict(X_query, query_chunk_size=1024)` allows larger
chunks when the existing batch limits permit them.

### `resolve_recipe(group_size)`

Returns the preset selected by `group_size`, including the checkpoint filename,
expected SHA-256 and the grouping seeds used by the ensemble.

## Target groups

`group_size` caps the number of targets predicted together. The same checkpoint
supports every setting; only the grouping and preprocessing recipe change.

| `group_size` | Targets per group | Effect |
| --- | --- | --- |
| `1` | one | Each target gets its own group and forward pass |
| `2`, `4` | up to the cap | Intermediate sharing between targets |
| `8` (default) | up to eight | Fewer, fuller groups |
| `"all"` | every target | A single group covering all targets |

Each of the eight ensemble members covers every target and partitions the
targets into balanced groups up to the cap. Classification probabilities are
aligned to the original class order before averaging, and regression outputs are
averaged on the original target scales, so every output stays aligned with the
target order you passed to `fit`.

## Checkpoint

The Hugging Face repository hosts `lattice-mt.pt`, the 18.0M-parameter FP32
checkpoint used in the technical report. The checkpoint is 72.08 MB and
`config.json` records its filename and SHA-256. The loader reads the manifest
when available and verifies the checkpoint's SHA-256 before loading.

[Checkpoint files](https://huggingface.co/hachure-ai/Lattice-MT/tree/main)

- For offline use, pass `model_path="/path/to/lattice-mt.pt"` to `LatticeMT`.
- Pass `revision` to pin a Hub commit or tag. Supply both `repo_id` and
  `revision` to use a mirror with the same checkpoint.
- Use `resolve_recipe(group_size)` to inspect the preset and expected checksum.

## Examples

```bash
python examples/01_quickstart.py --checkpoint /path/to/lattice-mt.pt
python examples/02_target_groups.py
```

[`01_quickstart.py`](examples/01_quickstart.py) predicts two different target
types from the same table and accepts `--device` and `--group-size`.
[`02_target_groups.py`](examples/02_target_groups.py) prints the preset and
checkpoint used by each `group_size`.

## Development

Install the package in editable mode, then run the unit tests:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Set `LATTICE_MT_TEST_CHECKPOINT` to an absolute path to `lattice-mt.pt` to
include the real-weight CPU test, which is skipped otherwise.

## Repository layout

```text
src/lattice_mt/    inference package: model, preprocessing, recipes
examples/         runnable examples for quick start and target groups
tests/            unit tests, including an optional real-weight CPU test
docs/             logo assets
```

## Citation

If you use Lattice-MT, cite the Lattice technical report.

[arXiv:2612.02229](https://arxiv.org/abs/2612.02229)

```bibtex
@misc{liu2026lattice,
  title         = {Lattice: From Tabular Foundation Models to General-Purpose Predictive Systems},
  author        = {Si-Yang Liu and Hao-Run Cai and Yi-Chen Zhu and Wei-Xiang Mao
                   and Guo Yu and Zhen Xu and Heng-Zhuang Li and Guannan Lai
                   and Di-Fei Song and Yu-Sheng Li and Zi-Rong Li and Hong-Lin Ren
                   and Jin-Hao Sheng and Shao-De Dong and Zhanli Li and An-Yang Ji
                   and De-Chuan Zhan and Lan-Zhe Guo and Jun-Peng Jiang and Han-Jia Ye},
  year          = {2026},
  eprint        = {2612.02229},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.02229}
}
```

## License and acknowledgements

- The Lattice-MT code is licensed under Apache 2.0. Component licenses and
  attribution are listed in the repository.
  [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
- The pretrained checkpoint is distributed under CC BY-NC 4.0.
  [Hugging Face model card](https://huggingface.co/hachure-ai/Lattice-MT)

Questions and bug reports are welcome in
[GitHub Issues](https://github.com/hachure-ai/Lattice-MT/issues).
