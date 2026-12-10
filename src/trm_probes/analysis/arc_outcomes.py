"""Audit solvability-label consistency across augmentations of each ARC task."""

import argparse
import csv
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_base_task_ids(data_dir, identifiers_path, num_samples):
    with open(identifiers_path, "r", encoding="utf-8") as file:
        identifier_names = json.load(file)

    puzzle_identifiers = np.load(
        os.path.join(data_dir, "all__puzzle_identifiers.npy"), mmap_mode="r"
    )
    puzzle_indices = np.load(
        os.path.join(data_dir, "all__puzzle_indices.npy"), mmap_mode="r"
    )
    if int(puzzle_indices[-1]) != num_samples:
        raise ValueError(
            f"Latent/data row mismatch: NPZ has {num_samples} rows, but "
            f"{data_dir} describes {int(puzzle_indices[-1])} rows"
        )

    sample_rows = np.searchsorted(
        puzzle_indices, np.arange(num_samples), side="right"
    ) - 1
    sample_identifier_ids = puzzle_identifiers[sample_rows]
    return np.asarray(
        [identifier_names[int(idx)].split("|||")[0] for idx in sample_identifier_ids]
    )


def balanced_indices(labels, seed):
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    class_size = min(len(positives), len(negatives))

    # Match scripts/create_balanced_test_set.py exactly.
    np.random.seed(seed)
    positives = np.random.choice(positives, size=class_size, replace=False)
    negatives = np.random.choice(negatives, size=class_size, replace=False)
    selected = np.concatenate([positives, negatives])
    selected.sort()
    return selected


def summarize(split_name, base_task_ids, labels):
    task_names, inverse = np.unique(base_task_ids, return_inverse=True)
    totals = np.bincount(inverse)
    solved = np.bincount(inverse, weights=labels).astype(np.int64)
    rows = []
    for task_name, total, solved_count in zip(task_names, totals, solved):
        if solved_count == total:
            category = "all_solved"
        elif solved_count == 0:
            category = "all_unsolved"
        else:
            category = "mixed"
        rows.append(
            {
                "split": split_name,
                "base_task_id": task_name,
                "num_examples": int(total),
                "solved_examples": int(solved_count),
                "unsolved_examples": int(total - solved_count),
                "solved_fraction": float(solved_count / total),
                "outcome_category": category,
            }
        )

    counts = {
        category: sum(row["outcome_category"] == category for row in rows)
        for category in ("all_solved", "all_unsolved", "mixed")
    }
    num_tasks = len(rows)
    summary = {
        "split": split_name,
        "num_examples": len(labels),
        "num_base_tasks": num_tasks,
        "solved_examples": int(labels.sum()),
        "unsolved_examples": int(len(labels) - labels.sum()),
    }
    for category, count in counts.items():
        summary[f"{category}_tasks"] = count
        summary[f"{category}_percent"] = 100.0 * count / num_tasks
    return summary, rows


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, summaries):
    with open(path, "w", encoding="utf-8") as file:
        file.write("# ARC Outcome Consistency by Base Task\n\n")
        file.write(
            "A sample is labelled solved when it is correct at any saved outer step "
            "(`raw_accuracies.max(axis=1)`). Augmentation suffixes are removed from puzzle "
            "identifiers before grouping. Percentages use base tasks as the denominator.\n\n"
        )
        file.write(
            "| Pool | Examples | Base tasks | All solved | All unsolved | Mixed |\n"
        )
        file.write("| --- | ---: | ---: | ---: | ---: | ---: |\n")
        for row in summaries:
            file.write(
                f"| {row['split']} | {row['num_examples']} | {row['num_base_tasks']} | "
                f"{row['all_solved_tasks']} ({row['all_solved_percent']:.2f}%) | "
                f"{row['all_unsolved_tasks']} ({row['all_unsolved_percent']:.2f}%) | "
                f"{row['mixed_tasks']} ({row['mixed_percent']:.2f}%) |\n"
            )
        file.write(
            "\nThe balanced held-out pool is included for traceability, but it is not a "
            "complete augmentation-consistency audit because class balancing removes "
            "individual examples. Use `heldout_test_full` for the primary test-set result.\n"
        )


def plot_distributions(path, grouped_rows):
    fig, axes = plt.subplots(1, len(grouped_rows), figsize=(9.0, 2.8), constrained_layout=True)
    bins = np.linspace(0.0, 1.0, 21)
    for axis, (split_name, rows) in zip(np.atleast_1d(axes), grouped_rows.items()):
        fractions = [row["solved_fraction"] for row in rows]
        axis.hist(fractions, bins=bins, color="#2878B5", edgecolor="white")
        axis.set_title(split_name.replace("_", " ").title())
        axis.set_xlabel("Solved fraction per base task")
        axis.set_xlim(0.0, 1.0)
        axis.grid(axis="y", alpha=0.25)
    axes = np.atleast_1d(axes)
    axes[0].set_ylabel("Base tasks")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/arc1concept-aug-1000")
    parser.add_argument("--balance-seed", type=int, default=42)
    parser.add_argument(
        "--output-dir", default="runs/arc/outcome_consistency"
    )
    args = parser.parse_args()

    identifiers_path = os.path.join(args.root, "identifiers.json")
    specifications = [
        (
            "train_full",
            os.path.join(args.root, "probe_train_subset_128"),
            os.path.join(args.root, "probe_train_latents_post.npz"),
        ),
        (
            "heldout_test_full",
            os.path.join(args.root, "probe_test_subset_128"),
            os.path.join(args.root, "probe_test_latents_post.npz"),
        ),
    ]

    summaries = []
    grouped_rows = {}
    test_ids = None
    test_labels = None
    for split_name, data_dir, npz_path in specifications:
        with np.load(npz_path) as data:
            labels = data["raw_accuracies"].max(axis=1).astype(np.int64)
        base_task_ids = load_base_task_ids(
            data_dir, identifiers_path, num_samples=len(labels)
        )
        summary, rows = summarize(split_name, base_task_ids, labels)
        summaries.append(summary)
        grouped_rows[split_name] = rows
        if split_name == "heldout_test_full":
            test_ids, test_labels = base_task_ids, labels

    selected = balanced_indices(test_labels, args.balance_seed)
    summary, rows = summarize(
        "heldout_test_balanced", test_ids[selected], test_labels[selected]
    )
    summaries.append(summary)
    grouped_rows["heldout_test_balanced"] = rows

    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(args.output_dir, "summary.csv")
    per_task_path = os.path.join(args.output_dir, "per_base_task.csv")
    markdown_path = os.path.join(args.output_dir, "README.md")
    plot_path = os.path.join(args.output_dir, "solved_fraction_distribution.png")
    write_csv(summary_path, summaries)
    write_csv(per_task_path, [row for rows in grouped_rows.values() for row in rows])
    write_markdown(markdown_path, summaries)
    plot_distributions(plot_path, grouped_rows)

    print("\nARC OUTCOME CONSISTENCY BY BASE TASK")
    print("=" * 76)
    for row in summaries:
        print(
            f"{row['split']}: N={row['num_examples']}, tasks={row['num_base_tasks']} | "
            f"all solved={row['all_solved_tasks']} ({row['all_solved_percent']:.2f}%) | "
            f"all unsolved={row['all_unsolved_tasks']} ({row['all_unsolved_percent']:.2f}%) | "
            f"mixed={row['mixed_tasks']} ({row['mixed_percent']:.2f}%)"
        )
    print(f"Saved {os.path.abspath(summary_path)}")
    print(f"Saved {os.path.abspath(per_task_path)}")
    print(f"Saved {os.path.abspath(plot_path)}")


if __name__ == "__main__":
    main()
