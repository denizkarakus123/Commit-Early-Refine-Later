"""Compute lagged cosine statistics for corrected ARC outer-state updates."""

import argparse
import csv
import os

import numpy as np


def mean_lagged_update_cosine(states, lag, chunk_size):
    total = 0.0
    count = 0
    zero_norm_pairs = 0
    for start in range(0, len(states), chunk_size):
        chunk = states[start : start + chunk_size].astype(np.float32)
        updates = np.diff(chunk, axis=1)
        earlier = updates[:, :-lag, :]
        later = updates[:, lag:, :]
        numerator = np.sum(earlier * later, axis=-1, dtype=np.float32)
        denominator = np.linalg.norm(earlier, axis=-1) * np.linalg.norm(
            later, axis=-1
        )
        valid = denominator > 0
        cosines = numerator[valid] / denominator[valid]
        total += cosines.sum(dtype=np.float64)
        count += len(cosines)
        zero_norm_pairs += int((~valid).sum())
    return total / count, count, zero_norm_pairs


def analyze(path, pool_name, chunk_size):
    rows = []
    with np.load(path) as data:
        if str(data.get("latent_timing", "")) != "post":
            raise ValueError(f"{path} is not marked as post-update latent timing")
        if not np.array_equal(data["outer_step_numbers"], np.arange(1, 17)):
            raise ValueError(f"{path} does not contain semantic outer steps 1..16")
        for family, key in (("zL", "raw_latents_L"), ("zH", "raw_latents_H")):
            states = data[key]
            if states.ndim != 3 or states.shape[1] != 16:
                raise ValueError(f"Expected {key} shape (N,16,D), got {states.shape}")
            for lag in (1, 2):
                mean, count, zero_norm_pairs = mean_lagged_update_cosine(
                    states, lag, chunk_size
                )
                rows.append(
                    {
                        "pool": pool_name,
                        "npz_path": os.path.abspath(path),
                        "latent_family": family,
                        "num_examples": len(states),
                        "num_outer_states": states.shape[1],
                        "num_update_vectors_per_example": states.shape[1] - 1,
                        "update_lag": lag,
                        "update_pairs_per_example": states.shape[1] - 1 - lag,
                        "cosine_pairs": count,
                        "zero_norm_pairs": zero_norm_pairs,
                        "mean_cosine": mean,
                    }
                )
    return rows


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, rows):
    with open(path, "w", encoding="utf-8") as file:
        file.write("# ARC Outer-Trajectory Oscillation Statistics\n\n")
        file.write(
            "For corrected outer states `z1,...,z16`, updates are defined as "
            "`delta_t = z_t - z_(t-1)`, producing 15 update vectors per example. "
            "Lag-1 averages `cos(delta_t, delta_(t-1))` over 14 update pairs per "
            "example; lag-2 averages over 13 pairs. Means pool all examples and "
            "valid transition pairs.\n\n"
        )
        file.write("| Pool | Family | Lag-1 cosine | Lag-2 cosine |\n")
        file.write("| --- | --- | ---: | ---: |\n")
        for pool in dict.fromkeys(row["pool"] for row in rows):
            for family in ("zL", "zH"):
                selected = {
                    row["update_lag"]: row
                    for row in rows
                    if row["pool"] == pool and row["latent_family"] == family
                }
                file.write(
                    f"| {pool} | {family} | {selected[1]['mean_cosine']:.6f} | "
                    f"{selected[2]['mean_cosine']:.6f} |\n"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-npz",
        default="data/arc1concept-aug-1000/probe_train_latents_post.npz",
    )
    parser.add_argument(
        "--test-npz",
        default="data/arc1concept-aug-1000/probe_test_latents_post.npz",
    )
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument(
        "--output-dir", default="runs/arc/outer_oscillation_post_update"
    )
    args = parser.parse_args()

    rows = []
    rows.extend(analyze(args.train_npz, "train_full", args.chunk_size))
    rows.extend(analyze(args.test_npz, "heldout_test_full", args.chunk_size))
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "oscillation_statistics.csv")
    markdown_path = os.path.join(args.output_dir, "README.md")
    write_csv(csv_path, rows)
    write_markdown(markdown_path, rows)

    print("ARC OUTER UPDATE COSINES (CORRECTED STEPS 1..16)")
    print("=" * 64)
    for pool in ("train_full", "heldout_test_full"):
        for family in ("zL", "zH"):
            selected = {
                row["update_lag"]: row
                for row in rows
                if row["pool"] == pool and row["latent_family"] == family
            }
            print(
                f"{pool:18s} {family}: lag-1={selected[1]['mean_cosine']:.6f}, "
                f"lag-2={selected[2]['mean_cosine']:.6f}"
            )
    print(f"Saved {os.path.abspath(csv_path)}")


if __name__ == "__main__":
    main()
