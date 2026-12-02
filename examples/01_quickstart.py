"""Predict two different target types from the same input table."""

import argparse

import numpy as np

from lattice_mt import LatticeMT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device")
    parser.add_argument("--group-size", choices=("1", "2", "4", "8", "all"), default="8")
    args = parser.parse_args()
    group_size = "all" if args.group_size == "all" else int(args.group_size)

    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 5))
    Y = np.empty((32, 2), dtype=object)
    Y[:, 0] = np.where(X[:32, 0] > 0, "high", "low")
    Y[:, 1] = X[:32, 1] - X[:32, 2]

    model = LatticeMT(
        model_path=args.checkpoint,
        target_types=["classification", "regression"],
        target_names=["level", "amount"],
        group_size=group_size,
        device=args.device,
    ).fit(X[:32], Y)
    result = model.predict_multi_target(X[32:])
    print(result.prediction)
    print(result.target_matrices[0].classes)
    print(result.target_matrices[0].values)


if __name__ == "__main__":
    main()
