"""Replay the ARC probe split from the released base-task lists."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import shutil

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Prepared ARC test directory")
    parser.add_argument("--train-tasks", type=Path, default=Path("config/splits/arc-train-base-tasks.txt"))
    parser.add_argument("--test-tasks", type=Path, default=Path("config/splits/arc-test-base-tasks.txt"))
    parser.add_argument("--out", type=Path, default=Path("runs/arc-split"))
    args = parser.parse_args()
    identifier_file = args.source.parent / "identifiers.json"
    with identifier_file.open(encoding="utf-8") as file:
        names = json.load(file)
    identifiers = np.load(args.source / "all__puzzle_identifiers.npy")
    puzzle_offsets = np.load(args.source / "all__puzzle_indices.npy")
    groups = defaultdict(list)
    for index, identifier in enumerate(identifiers):
        groups[names[identifier].split("|||", 1)[0]].append(index)

    train_tasks = set(args.train_tasks.read_text(encoding="utf-8").split())
    test_tasks = set(args.test_tasks.read_text(encoding="utf-8").split())
    if not train_tasks or not test_tasks or train_tasks & test_tasks or (train_tasks | test_tasks) - groups.keys():
        parser.error("Expected disjoint, non-empty base-task lists from the source data.")
    arrays = {key: np.load(args.source / f"all__{key}.npy", mmap_mode="r")
              for key in ("inputs", "labels")}

    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(identifier_file, args.out / "identifiers.json")
    for name, split_tasks in (("train", train_tasks), ("test", test_tasks)):
        rng = random.Random(42)
        chosen = []
        for task in sorted(split_tasks):
            puzzles = groups[task]
            chosen.extend(rng.sample(puzzles, 128) if len(puzzles) > 128 else puzzles)
        chosen.sort()
        output = args.out / f"probe_{name}_subset_128"
        output.mkdir()
        rows = [slice(puzzle_offsets[i], puzzle_offsets[i + 1]) for i in chosen]
        for key, values in arrays.items():
            np.save(output / f"all__{key}.npy", np.concatenate([values[row] for row in rows]))
        selected = identifiers[chosen]
        np.save(output / "all__puzzle_identifiers.npy", selected)
        np.save(output / "all__puzzle_indices.npy", np.cumsum([0, *(row.stop - row.start for row in rows)]))
        base = np.asarray([names[identifier].split("|||", 1)[0] for identifier in selected])
        boundaries = np.flatnonzero(base[1:] != base[:-1]) + 1
        np.save(output / "all__group_indices.npy", np.r_[0, boundaries, len(base)])
        print(f"{name}: {len(split_tasks)} ARC base tasks and {len(selected)} puzzle identifiers")


if __name__ == "__main__":
    main()
