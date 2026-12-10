import argparse
import json
import os
import random

import numpy as np


ARRAY_FILES = [
    "all__inputs.npy",
    "all__labels.npy",
    "all__puzzle_identifiers.npy",
    "all__puzzle_indices.npy",
    "all__group_indices.npy",
]


def copy_metadata(in_dir, out_dir, num_examples, num_puzzles, num_groups):
    src_json = os.path.join(in_dir, "dataset.json")
    if not os.path.exists(src_json):
        return

    with open(src_json, "r") as f:
        meta = json.load(f)

    meta["total_puzzles"] = int(num_puzzles)
    meta["total_groups"] = int(num_groups)
    if num_groups > 0:
        meta["mean_puzzle_examples"] = float(num_puzzles / num_groups)

    with open(os.path.join(out_dir, "dataset.json"), "w") as f:
        json.dump(meta, f)


def select_puzzles_by_group(group_indices, max_groups, max_per_group, seed):
    rng = random.Random(seed)
    selected = []
    group_ids = list(range(len(group_indices) - 1))

    if max_groups is not None and max_groups < len(group_ids):
        group_ids = sorted(rng.sample(group_ids, max_groups))

    for group_id in group_ids:
        start = int(group_indices[group_id])
        end = int(group_indices[group_id + 1])
        puzzle_ids = list(range(start, end))
        if max_per_group is not None and max_per_group < len(puzzle_ids):
            puzzle_ids = sorted(rng.sample(puzzle_ids, max_per_group))
        selected.append((group_id, puzzle_ids))

    return selected


def select_puzzles_flat(num_puzzles, max_samples, seed):
    puzzle_ids = list(range(num_puzzles))
    if max_samples is not None and max_samples < num_puzzles:
        rng = random.Random(seed)
        puzzle_ids = sorted(rng.sample(puzzle_ids, max_samples))
    return [(i, [puzzle_id]) for i, puzzle_id in enumerate(puzzle_ids)]


def build_subset(args):
    os.makedirs(args.out_dir, exist_ok=True)

    inputs = np.load(os.path.join(args.in_dir, "all__inputs.npy"), mmap_mode="r")
    labels = np.load(os.path.join(args.in_dir, "all__labels.npy"), mmap_mode="r")
    identifiers = np.load(os.path.join(args.in_dir, "all__puzzle_identifiers.npy"), mmap_mode="r")
    puzzle_indices = np.load(os.path.join(args.in_dir, "all__puzzle_indices.npy"), mmap_mode="r")

    group_path = os.path.join(args.in_dir, "all__group_indices.npy")
    group_indices = np.load(group_path, mmap_mode="r") if os.path.exists(group_path) else None

    num_puzzles = len(puzzle_indices) - 1
    if group_indices is not None and (args.max_groups is not None or args.max_per_group is not None):
        selected_groups = select_puzzles_by_group(group_indices, args.max_groups, args.max_per_group, args.seed)
    else:
        selected_groups = select_puzzles_flat(num_puzzles, args.max_samples, args.seed)

    out_inputs = []
    out_labels = []
    out_identifiers = []
    out_puzzle_indices = [0]
    out_group_indices = [0]
    current_examples = 0
    current_puzzles = 0

    for _group_id, puzzle_ids in selected_groups:
        kept_in_group = 0
        for puzzle_id in puzzle_ids:
            start = int(puzzle_indices[puzzle_id])
            end = int(puzzle_indices[puzzle_id + 1])
            if end <= start:
                continue

            out_inputs.append(np.asarray(inputs[start:end]))
            out_labels.append(np.asarray(labels[start:end]))
            out_identifiers.append(int(identifiers[puzzle_id]))
            current_examples += end - start
            current_puzzles += 1
            kept_in_group += 1
            out_puzzle_indices.append(current_examples)

        if kept_in_group > 0:
            out_group_indices.append(current_puzzles)

    if not out_inputs:
        raise RuntimeError("No samples were selected; check max_groups/max_per_group/max_samples.")

    out_inputs = np.concatenate(out_inputs, axis=0)
    out_labels = np.concatenate(out_labels, axis=0)
    out_identifiers = np.array(out_identifiers, dtype=identifiers.dtype)
    out_puzzle_indices = np.array(out_puzzle_indices, dtype=puzzle_indices.dtype)
    out_group_indices = np.array(out_group_indices, dtype=group_indices.dtype if group_indices is not None else np.int32)

    np.save(os.path.join(args.out_dir, "all__inputs.npy"), out_inputs)
    np.save(os.path.join(args.out_dir, "all__labels.npy"), out_labels)
    np.save(os.path.join(args.out_dir, "all__puzzle_identifiers.npy"), out_identifiers)
    np.save(os.path.join(args.out_dir, "all__puzzle_indices.npy"), out_puzzle_indices)
    np.save(os.path.join(args.out_dir, "all__group_indices.npy"), out_group_indices)

    copy_metadata(args.in_dir, args.out_dir, len(out_inputs), len(out_identifiers), len(out_group_indices) - 1)

    src_identifiers = os.path.join(os.path.dirname(args.in_dir), "identifiers.json")
    if os.path.exists(src_identifiers):
        dst_identifiers = os.path.join(os.path.dirname(args.out_dir), "identifiers.json")
        if not os.path.exists(dst_identifiers):
            with open(src_identifiers, "r") as f:
                identifiers_map = json.load(f)
            with open(dst_identifiers, "w") as f:
                json.dump(identifiers_map, f)

    print(f"Saved {len(out_inputs)} examples, {len(out_identifiers)} puzzles, {len(out_group_indices) - 1} groups to {args.out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Create a probe-sized subset from TRM dataset arrays.")
    parser.add_argument("--in-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-groups", type=int, default=None, help="Maximum base groups to keep")
    parser.add_argument("--max-per-group", type=int, default=None, help="Maximum puzzles/examples per group")
    parser.add_argument("--max-samples", type=int, default=None, help="Flat maximum number of puzzles when not sampling by group")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_subset(args)


if __name__ == "__main__":
    main()
