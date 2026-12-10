import argparse
import json
import os
import random

import numpy as np


def copy_identifiers(in_dir, out_dirs):
    src = os.path.join(os.path.dirname(in_dir), "identifiers.json")
    if not os.path.exists(src):
        return
    with open(src, "r") as f:
        identifiers = json.load(f)
    for out_dir in out_dirs:
        dst = os.path.join(os.path.dirname(out_dir), "identifiers.json")
        if not os.path.exists(dst):
            with open(dst, "w") as f:
                json.dump(identifiers, f)


def write_subset(in_dir, out_dir, group_ids, group_indices, puzzle_indices, inputs, labels, identifiers):
    os.makedirs(out_dir, exist_ok=True)

    out_inputs = []
    out_labels = []
    out_identifiers = []
    out_puzzle_indices = [0]
    out_group_indices = [0]
    current_examples = 0
    current_puzzles = 0

    for group_id in group_ids:
        group_start = int(group_indices[group_id])
        group_end = int(group_indices[group_id + 1])
        kept = 0

        for puzzle_id in range(group_start, group_end):
            start = int(puzzle_indices[puzzle_id])
            end = int(puzzle_indices[puzzle_id + 1])
            if end <= start:
                continue

            out_inputs.append(np.asarray(inputs[start:end]))
            out_labels.append(np.asarray(labels[start:end]))
            out_identifiers.append(int(identifiers[puzzle_id]))
            current_examples += end - start
            current_puzzles += 1
            kept += 1
            out_puzzle_indices.append(current_examples)

        if kept > 0:
            out_group_indices.append(current_puzzles)

    if not out_inputs:
        raise RuntimeError(f"No examples selected for {out_dir}")

    out_inputs = np.concatenate(out_inputs, axis=0)
    out_labels = np.concatenate(out_labels, axis=0)
    out_identifiers = np.array(out_identifiers, dtype=identifiers.dtype)
    out_puzzle_indices = np.array(out_puzzle_indices, dtype=puzzle_indices.dtype)
    out_group_indices = np.array(out_group_indices, dtype=group_indices.dtype)

    np.save(os.path.join(out_dir, "all__inputs.npy"), out_inputs)
    np.save(os.path.join(out_dir, "all__labels.npy"), out_labels)
    np.save(os.path.join(out_dir, "all__puzzle_identifiers.npy"), out_identifiers)
    np.save(os.path.join(out_dir, "all__puzzle_indices.npy"), out_puzzle_indices)
    np.save(os.path.join(out_dir, "all__group_indices.npy"), out_group_indices)

    src_json = os.path.join(in_dir, "dataset.json")
    if os.path.exists(src_json):
        with open(src_json, "r") as f:
            meta = json.load(f)
        meta["total_puzzles"] = int(len(out_identifiers))
        meta["total_groups"] = int(len(out_group_indices) - 1)
        if meta["total_groups"] > 0:
            meta["mean_puzzle_examples"] = float(len(out_identifiers) / meta["total_groups"])
        with open(os.path.join(out_dir, "dataset.json"), "w") as f:
            json.dump(meta, f)

    print(f"Saved {len(out_inputs)} examples, {len(out_identifiers)} puzzles, {len(out_group_indices) - 1} groups to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Split a TRM dataset directory into disjoint probe train/test directories by group.")
    parser.add_argument("--in-dir", required=True)
    parser.add_argument("--train-out", required=True)
    parser.add_argument("--test-out", required=True)
    parser.add_argument("--train-frac", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.0 < args.train_frac < 1.0:
        raise ValueError("--train-frac must be between 0 and 1")

    inputs = np.load(os.path.join(args.in_dir, "all__inputs.npy"), mmap_mode="r")
    labels = np.load(os.path.join(args.in_dir, "all__labels.npy"), mmap_mode="r")
    identifiers = np.load(os.path.join(args.in_dir, "all__puzzle_identifiers.npy"), mmap_mode="r")
    puzzle_indices = np.load(os.path.join(args.in_dir, "all__puzzle_indices.npy"), mmap_mode="r")
    group_indices = np.load(os.path.join(args.in_dir, "all__group_indices.npy"), mmap_mode="r")

    group_ids = list(range(len(group_indices) - 1))
    random.Random(args.seed).shuffle(group_ids)
    split_at = int(round(len(group_ids) * args.train_frac))
    train_groups = sorted(group_ids[:split_at])
    test_groups = sorted(group_ids[split_at:])

    write_subset(args.in_dir, args.train_out, train_groups, group_indices, puzzle_indices, inputs, labels, identifiers)
    write_subset(args.in_dir, args.test_out, test_groups, group_indices, puzzle_indices, inputs, labels, identifiers)
    copy_identifiers(args.in_dir, [args.train_out, args.test_out])


if __name__ == "__main__":
    main()
