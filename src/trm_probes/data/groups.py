"""Identify the base tasks used for grouped probe splits."""

import json
from pathlib import Path

import numpy as np


def load_task_ids(data_dir, num_samples, *, require_base_ids=False):
    data_dir = Path(data_dir)
    puzzle_indices = np.load(data_dir / "all__puzzle_indices.npy")
    if not len(puzzle_indices) or puzzle_indices[0] != 0 or puzzle_indices[-1] < num_samples:
        raise ValueError(f"Invalid puzzle indices in {data_dir} for {num_samples} examples")
    sample_puzzles = np.searchsorted(puzzle_indices, np.arange(num_samples), side="right") - 1

    for path in (data_dir / "identifiers.json", data_dir.parent / "identifiers.json"):
        if path.is_file():
            with path.open(encoding="utf-8") as file:
                names = json.load(file)
            puzzle_ids = np.load(data_dir / "all__puzzle_identifiers.npy")
            base_ids = np.asarray([names[idx].split("|||", 1)[0] for idx in puzzle_ids])
            task_ids = base_ids[sample_puzzles]
            if require_base_ids or len(np.unique(task_ids)) > 1:
                return task_ids

    group_path = data_dir / "all__group_indices.npy"
    if not require_base_ids and group_path.is_file():
        group_indices = np.load(group_path)
        task_ids = np.searchsorted(group_indices, sample_puzzles, side="right") - 1
        if len(np.unique(task_ids)) > 1:
            return task_ids
    raise ValueError(f"Could not find the required task groups in {data_dir}")
