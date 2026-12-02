# Third-party notices

Model and inference utilities include adaptations of TabICLv2, copyright ©
2025 Soda team @ Inria, under the BSD 3-Clause License.
[Upstream source](https://github.com/soda-inria/tabicl) ·
[License terms](licenses/BSD-3-Clause.txt).

The ECDF rank metadata in the model embeddings follows the TabPFN v3.5
design, as in Lattice. [Lattice attribution](https://github.com/hachure-ai/Lattice/blob/main/NOTICE) ·
[TabPFN](https://github.com/PriorLabs/TabPFN).

Numerical preprocessing includes adaptations of NVIDIA structured-data-models.
Copyright © 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
The release also adapts the cyclic target-category shift from the NVIDIA
implementation at `5bb117858fe364ae328b674277e7302891f7a56d` for prealigned labels.
The component's Apache License, Version 2.0 and modification notice accompany
the source and distributions.
[Upstream source](https://github.com/NVIDIA/structured-data-models) ·
[License](src/lattice_mt/_sklearn/lattice_preprocessing/LICENSE) ·
[Notice](src/lattice_mt/_sklearn/lattice_preprocessing/NOTICE).

The estimator validation utilities are adapted from scikit-learn. See
[licenses/scikit-learn-BSD-3-Clause.txt](licenses/scikit-learn-BSD-3-Clause.txt).
The rotary embedding implementation is derived from rotary-embedding-torch.
See [licenses/rotary-embedding-torch-MIT.txt](licenses/rotary-embedding-torch-MIT.txt).

Component terms apply to their respective code. Existing terms for the
pretrained checkpoints continue to apply.
