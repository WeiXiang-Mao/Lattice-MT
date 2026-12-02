# Lattice-MT

Lattice-MT is a tabular foundation model for joint multi-target prediction. A
table can contain classification targets, regression targets, or both. The
model shares feature and row processing across targets in each group and
predicts from labeled examples in context.

[Paper](https://arxiv.org/abs/2612.02229) · [Weights](https://huggingface.co/hachure-ai/Lattice-MT) · [Lattice](https://github.com/hachure-ai/Lattice)

## Installation

Lattice-MT requires Python 3.11 or later and PyTorch 2.7 or later. Install the
PyTorch build for your hardware, then clone and install Lattice-MT.

```bash
git clone https://github.com/hachure-ai/Lattice-MT.git
cd Lattice-MT
python -m pip install -e .
```

## Quick start

For a private checkpoint repository, sign in with `hf auth login` or set
`HF_TOKEN` to a token with read access to the weights. The first call to `fit`
downloads and caches the checkpoint. For a local checkpoint, pass
`model_path="/path/to/lattice-mt.pt"` to the estimator.

```python
import numpy as np

from lattice_mt import LatticeMT

rng = np.random.default_rng(7)
X = rng.normal(size=(40, 5))
Y = np.empty((32, 2), dtype=object)
Y[:, 0] = np.where(X[:32, 0] > 0, "high", "low")
Y[:, 1] = X[:32, 1] - X[:32, 2]

model = LatticeMT(
    target_types=["classification", "regression"],
    target_names=["level", "amount"],
    group_size=8,
)
model.fit(X[:32], Y)
result = model.predict_multi_target(X[32:])
print(result.prediction)                  # Query rows × target columns
print(result.target_matrices[0].classes)  # Class order
print(result.target_matrices[0].values)   # Class probabilities
```

`fit(X, Y)` prepares the labeled context with frozen network weights. Use
`predict(X_query)` for the prediction matrix alone. When all targets share a
type, pass a single `target_types="classification"` or `"regression"`. Give
mixed targets as an object array or a DataFrame. For feature DataFrames, use
the same column names and order for fit and prediction. For NumPy features,
use `categorical_indices=[...]` to identify categorical columns. Set
`device="cpu"` or `device="cuda:0"` explicitly when needed.

## Target groups

`group_size` accepts `1`, `2`, `4`, `8` (default), and `"all"`. Each of eight
rounds predicts every target. Targets are partitioned into balanced groups of
at most the given size. With `1`, each group is a singleton. With `"all"`, every
round predicts all targets jointly.

Each group size has a fixed preprocessing recipe. Classification
probabilities are aligned to the original class order before averaging.
Regression outputs are averaged on their original scales. Change the group size
for a prediction without fitting again with `model.predict(X_query, group_size=4)`.

## Checkpoint

Lattice-MT resolves `lattice-mt.pt` from the
[official Hugging Face repository](https://huggingface.co/hachure-ai/Lattice-MT)
at the first fit. The loader reads the release manifest in `config.json`
when available and checks the downloaded weights against the catalog's
SHA-256. Pass `revision` to select a release tag or commit, or pass `repo_id`
and `revision` to use a mirror. Use `model_path` for offline inference.
`resolve_recipe(group_size)` returns the chosen
recipe and checksum.

## Examples and tests

Run `python examples/01_quickstart.py --checkpoint /path/to/lattice-mt.pt`
or `python examples/02_target_groups.py`. Run the unit tests with
`python -m unittest discover -s tests -v`. Set `LATTICE_MT_TEST_CHECKPOINT` to
an absolute path to `lattice-mt.pt` to include the real-weight CPU test.

## Citation

Cite *Lattice: From Tabular Foundation Models to General-Purpose Predictive
Systems* ([arXiv:2612.02229](https://arxiv.org/abs/2612.02229)).

## License and acknowledgements

The Lattice-MT code is licensed under the [Apache License 2.0](LICENSE).
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for component licenses
and attribution. The pretrained checkpoint is distributed separately through
[Hugging Face](https://huggingface.co/hachure-ai/Lattice-MT).
