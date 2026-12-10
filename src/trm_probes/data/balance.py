"""Select a reproducible balanced subset of a probe-test latent file."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-npz", type=Path, required=True)
    parser.add_argument("--out-npz", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--indices", type=Path, help="Replay the published held-out membership")
    selection.add_argument("--save-indices", type=Path, help="Select and save membership with seed 42")
    args = parser.parse_args()

    if args.in_npz.resolve() == args.out_npz.resolve():
        parser.error("Use a new filename for the balanced file.")
    with np.load(args.in_npz, allow_pickle=False) as arrays:
        outcomes = arrays["raw_accuracies"]
        labels = outcomes.max(axis=1)
        if args.indices:
            balanced = np.load(args.indices, allow_pickle=False)
            if (balanced.ndim != 1 or balanced.size == 0 or balanced.dtype.kind not in "iu"
                    or balanced.min() < 0 or balanced.max() >= len(labels)
                    or len(np.unique(balanced)) != balanced.size):
                parser.error("Expected a non-empty array of unique held-out indices in range.")
        else:
            rng = np.random.RandomState(42)
            positive = np.flatnonzero(labels == 1)
            negative = np.flatnonzero(labels == 0)
            half = min(len(positive), len(negative))
            balanced = np.sort(np.concatenate(
                [rng.choice(group, size=half, replace=False) for group in (positive, negative)]
            ))
        chosen = labels[balanced]
        if len(chosen) == 0 or np.count_nonzero(chosen == 1) != np.count_nonzero(chosen == 0):
            parser.error("Selected rows must contain both labels in equal numbers.")
        output = {}
        for key in arrays.files:
            array = outcomes if key == "raw_accuracies" else arrays[key]
            per_example = key.startswith("raw_") and array.ndim and array.shape[0] == len(labels)
            output[key] = array[balanced] if per_example else array
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, **output)
    if args.save_indices:
        args.save_indices.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_indices, balanced)


if __name__ == "__main__":
    main()
