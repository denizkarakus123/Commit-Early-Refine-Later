"""Compare row-ordered and base-task-grouped ARC prequential coding."""

import argparse
import csv
import gc
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from trm_probes.analysis.arc_outcomes import load_base_task_ids
from trm_probes.analysis.prequential import FRACTIONS, LegacyMLP112, set_seed
from trm_probes.analysis.prequential_order import paired_balanced_order


STEPS = (1, 16)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def atomic_json(path, value):
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")
    os.replace(temporary, path)


def load_balanced_pool(npz_path, data_dir, identifiers_path, balance_seed):
    with np.load(npz_path) as data:
        outer_steps = data.get("outer_step_numbers")
        if outer_steps is None or not np.array_equal(outer_steps, np.arange(1, 17)):
            raise ValueError(
                f"{npz_path} is not a corrected post-update 1..16 trajectory"
            )
        labels_all = data["raw_accuracies"].max(axis=1).astype(np.float32)
        positives = np.flatnonzero(labels_all == 1)
        negatives = np.flatnonzero(labels_all == 0)
        class_size = min(len(positives), len(negatives))
        rng = np.random.default_rng(balance_seed)
        selected = np.concatenate(
            [
                rng.choice(positives, size=class_size, replace=False),
                rng.choice(negatives, size=class_size, replace=False),
            ]
        )

        zl = data["raw_latents_L"]
        zh = data["raw_latents_H"]
        step1 = np.concatenate([zl[selected, 0], zh[selected, 0]], axis=1).astype(
            np.float32
        )
        step16 = np.concatenate([zl[selected, 15], zh[selected, 15]], axis=1).astype(
            np.float32
        )
        labels = labels_all[selected]

    all_task_ids = load_base_task_ids(
        data_dir, identifiers_path, num_samples=len(labels_all)
    )
    task_ids = all_task_ids[selected]
    if int(labels.sum()) * 2 != len(labels):
        raise ValueError("The selected coding pool is not exactly balanced")
    return step1, step16, labels, task_ids, selected


def target_boundaries(num_examples):
    boundaries = [int(round(fraction * num_examples)) for fraction in FRACTIONS]
    boundaries[-1] = num_examples
    return boundaries


def row_blocks(labels, seed):
    order = paired_balanced_order(labels, seed)
    boundaries = target_boundaries(len(labels))
    starts = [0] + boundaries[:-1]
    return [order[start:end] for start, end in zip(starts, boundaries)]


def grouped_blocks(task_ids, labels, seed):
    """Greedily pack whole tasks near target size and 50/50 class counts."""
    task_names, inverse = np.unique(task_ids, return_inverse=True)
    groups = []
    for task_index, task_name in enumerate(task_names):
        indices = np.flatnonzero(inverse == task_index)
        groups.append(
            {
                "task": str(task_name),
                "indices": indices,
                "n": len(indices),
                "p": int(labels[indices].sum()),
            }
        )

    rng = np.random.default_rng(seed)
    tie_order = rng.permutation(len(groups))
    tie_rank = {int(group_index): rank for rank, group_index in enumerate(tie_order)}
    remaining = set(range(len(groups)))
    targets = target_boundaries(len(labels))
    blocks = []
    assigned_n = 0
    assigned_p = 0

    for block_index, target_end in enumerate(targets):
        if block_index == len(targets) - 1:
            chosen = sorted(remaining, key=lambda index: tie_rank[index])
        else:
            desired_n = target_end - assigned_n
            desired_p = 0.5 * desired_n
            chosen = []
            block_n = 0
            block_p = 0

            def score(candidate_index=None):
                candidate_n = 0 if candidate_index is None else groups[candidate_index]["n"]
                candidate_p = 0 if candidate_index is None else groups[candidate_index]["p"]
                new_n = block_n + candidate_n
                new_p = block_p + candidate_p
                size_error = abs(new_n - desired_n) / max(desired_n, 1)
                class_error = abs(new_p - 0.5 * new_n) / max(desired_n, 1)
                prefix_error = abs(
                    (assigned_p + new_p) - 0.5 * (assigned_n + new_n)
                ) / max(target_end, 1)
                return size_error + 2.0 * class_error + prefix_error

            while remaining and block_n < desired_n:
                # Small seeded jitter varies similarly suitable task choices without
                # overwhelming the size/class-balance packing objective.
                candidates = [
                    (score(index) + 0.02 * rng.random(), tie_rank[index], index)
                    for index in remaining
                ]
                best = min(candidates)[2]
                chosen.append(best)
                remaining.remove(best)
                block_n += groups[best]["n"]
                block_p += groups[best]["p"]

        if not chosen:
            raise ValueError(f"Grouped block {block_index} is empty")
        indices = np.concatenate([groups[index]["indices"] for index in chosen])
        rng.shuffle(indices)
        blocks.append(indices)
        assigned_n += len(indices)
        assigned_p += int(labels[indices].sum())
        for index in chosen:
            remaining.discard(index)

    concatenated = np.concatenate(blocks)
    if len(concatenated) != len(labels) or len(np.unique(concatenated)) != len(labels):
        raise AssertionError("Grouped blocks do not partition the coding pool")
    block_task_sets = [set(task_ids[block]) for block in blocks]
    for left in range(len(block_task_sets)):
        for right in range(left + 1, len(block_task_sets)):
            if block_task_sets[left].intersection(block_task_sets[right]):
                raise AssertionError("A base task was split across grouped blocks")
    return blocks


def train_pair(x1, x16, labels, train_indices, args, paired_seed):
    set_seed(paired_seed)
    model1 = LegacyMLP112(input_dim=x1.shape[1]).to(x1.device)
    set_seed(paired_seed)
    model16 = LegacyMLP112(input_dim=x16.shape[1]).to(x16.device)
    optimizer1 = torch.optim.AdamW(
        model1.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    optimizer16 = torch.optim.AdamW(
        model16.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    train_indices = torch.as_tensor(train_indices, dtype=torch.long)

    for epoch in range(1, args.epochs + 1):
        model1.train()
        model16.train()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(paired_seed + epoch)
        epoch_order = torch.randperm(len(train_indices), generator=generator)
        for start in range(0, len(train_indices), args.batch_size):
            positions = epoch_order[start : start + args.batch_size]
            indices = train_indices.index_select(0, positions).to(x1.device)
            y_batch = labels.index_select(0, indices)
            loss1 = F.binary_cross_entropy_with_logits(
                model1(x1.index_select(0, indices)), y_batch
            )
            loss16 = F.binary_cross_entropy_with_logits(
                model16(x16.index_select(0, indices)), y_batch
            )
            optimizer1.zero_grad(set_to_none=True)
            optimizer16.zero_grad(set_to_none=True)
            (loss1 + loss16).backward()
            torch.nn.utils.clip_grad_norm_(model1.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(model16.parameters(), 1.0)
            optimizer1.step()
            optimizer16.step()

    model1.eval()
    model16.eval()
    return model1, model16


def codelength_bits(model, features, labels, indices, batch_size):
    indices = torch.as_tensor(indices, dtype=torch.long)
    total_nats = 0.0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size].to(features.device)
            logits = model(features.index_select(0, batch_indices))
            total_nats += F.binary_cross_entropy_with_logits(
                logits,
                labels.index_select(0, batch_indices),
                reduction="sum",
            ).item()
    return total_nats / math.log(2.0)


def block_diagnostic(ordering, seed, block_index, blocks, labels, task_ids, costs):
    encode_indices = blocks[block_index]
    train_indices = (
        np.concatenate(blocks[:block_index])
        if block_index > 0
        else np.empty(0, dtype=np.int64)
    )
    train_tasks = set(task_ids[train_indices])
    encode_tasks = set(task_ids[encode_indices])
    target_end = target_boundaries(len(labels))[block_index]
    actual_end = len(train_indices) + len(encode_indices)
    train_positives = int(labels[train_indices].sum())
    encode_positives = int(labels[encode_indices].sum())
    return {
        "ordering": ordering,
        "seed": seed,
        "block": block_index,
        "target_end_fraction": FRACTIONS[block_index],
        "target_end_examples": target_end,
        "actual_end_examples": actual_end,
        "boundary_deviation_examples": actual_end - target_end,
        "boundary_deviation_fraction": (actual_end - target_end) / len(labels),
        "train_examples": len(train_indices),
        "train_base_tasks": len(train_tasks),
        "train_positives": train_positives,
        "train_negatives": len(train_indices) - train_positives,
        "train_positive_fraction": (
            train_positives / len(train_indices) if len(train_indices) else ""
        ),
        "encode_examples": len(encode_indices),
        "encode_base_tasks": len(encode_tasks),
        "encode_positives": encode_positives,
        "encode_negatives": len(encode_indices) - encode_positives,
        "encode_positive_fraction": encode_positives / len(encode_indices),
        "train_encode_task_overlap": len(train_tasks.intersection(encode_tasks)),
        "step1_block_bits": costs[1],
        "step1_block_bits_per_example": costs[1] / len(encode_indices),
        "step16_block_bits": costs[16],
        "step16_block_bits_per_example": costs[16] / len(encode_indices),
        "encoder": "uniform_0.5" if block_index == 0 else "fixed_epoch_prefix_probe",
    }


def run_ordering(ordering, blocks, x1, x16, labels, task_ids, args, seed):
    prequential = {1: float(len(blocks[0])), 16: float(len(blocks[0]))}
    diagnostics = [
        block_diagnostic(
            ordering,
            seed,
            0,
            blocks,
            labels.detach().cpu().numpy(),
            task_ids,
            {1: float(len(blocks[0])), 16: float(len(blocks[0]))},
        )
    ]
    for block_index in range(1, len(blocks)):
        train_indices = np.concatenate(blocks[:block_index])
        encode_indices = blocks[block_index]
        overlap = set(task_ids[train_indices]).intersection(task_ids[encode_indices])
        if ordering == "grouped_task" and overlap:
            raise AssertionError(
                f"Seed {seed}, block {block_index}: {len(overlap)} grouped-task overlaps"
            )
        paired_seed = seed * 100 + block_index
        print(
            f"  {ordering} block {block_index}: train={len(train_indices)}, "
            f"encode={len(encode_indices)}, overlap_tasks={len(overlap)}"
        )
        model1, model16 = train_pair(
            x1, x16, labels, train_indices, args, paired_seed
        )
        costs = {
            1: codelength_bits(
                model1, x1, labels, encode_indices, args.eval_batch_size
            ),
            16: codelength_bits(
                model16, x16, labels, encode_indices, args.eval_batch_size
            ),
        }
        prequential[1] += costs[1]
        prequential[16] += costs[16]
        diagnostics.append(
            block_diagnostic(
                ordering,
                seed,
                block_index,
                blocks,
                labels.detach().cpu().numpy(),
                task_ids,
                costs,
            )
        )
        print(f"    step1={costs[1]:.3f} bits | step16={costs[16]:.3f} bits")
        del model1, model16
        gc.collect()
        if x1.device.type == "cuda":
            torch.cuda.empty_cache()
    return prequential, diagnostics


def summarize_seed(ordering, seed, prequential, final, num_examples):
    surplus = {step: prequential[step] - final[step] for step in STEPS}
    ratio = surplus[1] / surplus[16]
    return {
        "ordering": ordering,
        "seed": seed,
        "num_examples": num_examples,
        "L_preq_step1_bits": prequential[1],
        "L_preq_step1_bits_per_example": prequential[1] / num_examples,
        "L_preq_step16_bits": prequential[16],
        "L_preq_step16_bits_per_example": prequential[16] / num_examples,
        "L_final_step1_bits": final[1],
        "L_final_step16_bits": final[16],
        "S_preq_step1_bits": surplus[1],
        "S_preq_step1_bits_per_example": surplus[1] / num_examples,
        "S_preq_step16_bits": surplus[16],
        "S_preq_step16_bits_per_example": surplus[16] / num_examples,
        "S_step1_over_S_step16": ratio,
    }


def aggregate(per_seed_rows):
    metrics = [
        "L_preq_step1_bits",
        "L_preq_step16_bits",
        "L_final_step1_bits",
        "L_final_step16_bits",
        "S_preq_step1_bits",
        "S_preq_step16_bits",
        "S_step1_over_S_step16",
    ]
    rows = []
    for ordering in ("row_level", "grouped_task"):
        selected = [row for row in per_seed_rows if row["ordering"] == ordering]
        output = {"ordering": ordering, "num_seeds": len(selected)}
        for metric in metrics:
            values = np.asarray([row[metric] for row in selected], dtype=float)
            output[f"{metric}_mean"] = values.mean()
            output[f"{metric}_std"] = values.std(ddof=1)
        rows.append(output)
    return rows


def comparison_rows(aggregate_rows):
    by_ordering = {row["ordering"]: row for row in aggregate_rows}
    metrics = [
        "L_preq_step1_bits",
        "L_preq_step16_bits",
        "S_preq_step1_bits",
        "S_preq_step16_bits",
        "S_step1_over_S_step16",
    ]
    rows = []
    for metric in metrics:
        row_value = by_ordering["row_level"][f"{metric}_mean"]
        grouped_value = by_ordering["grouped_task"][f"{metric}_mean"]
        rows.append(
            {
                "metric": metric,
                "row_level_mean": row_value,
                "row_level_std": by_ordering["row_level"][f"{metric}_std"],
                "grouped_task_mean": grouped_value,
                "grouped_task_std": by_ordering["grouped_task"][f"{metric}_std"],
                "grouped_minus_row": grouped_value - row_value,
                "percent_change": (
                    100.0 * (grouped_value - row_value) / abs(row_value)
                    if row_value != 0
                    else float("nan")
                ),
            }
        )
    return rows


def diagnostic_summary(block_rows):
    rows = []
    for ordering in ("row_level", "grouped_task"):
        for seed in sorted({row["seed"] for row in block_rows}):
            selected = [
                row
                for row in block_rows
                if row["ordering"] == ordering and row["seed"] == seed
            ]
            encode_deviations = [
                abs(float(row["encode_positive_fraction"]) - 0.5) for row in selected
            ]
            prefix_deviations = [
                abs(float(row["train_positive_fraction"]) - 0.5)
                for row in selected
                if row["train_positive_fraction"] != ""
            ]
            rows.append(
                {
                    "ordering": ordering,
                    "seed": seed,
                    "max_abs_encode_class_deviation": max(encode_deviations),
                    "max_abs_train_prefix_class_deviation": max(prefix_deviations),
                    "max_abs_boundary_deviation_examples": max(
                        abs(int(row["boundary_deviation_examples"])) for row in selected
                    ),
                    "max_train_encode_task_overlap": max(
                        int(row["train_encode_task_overlap"]) for row in selected
                    ),
                }
            )
    return rows


def write_markdown(path, per_seed, aggregate_rows, comparisons, diagnostic_rows):
    aggregate_by_ordering = {row["ordering"]: row for row in aggregate_rows}
    grouped_diagnostics = [
        row for row in diagnostic_rows if row["ordering"] == "grouped_task"
    ]
    max_group_imbalance = max(
        row["max_abs_encode_class_deviation"] for row in grouped_diagnostics
    )
    max_boundary_deviation = max(
        row["max_abs_boundary_deviation_examples"] for row in grouped_diagnostics
    )
    ratio_std = aggregate_by_ordering["grouped_task"][
        "S_step1_over_S_step16_std"
    ]
    with open(path, "w", encoding="utf-8") as file:
        file.write("# Grouped ARC Prequential Sensitivity\n\n")
        file.write(
            "Corrected post-update outer steps 1 and 16 were compared with legacy MLP-112 "
            "probes (`Linear -> ReLU -> Linear`). Both conditions use the same balanced coding "
            "pool, fixed 20-epoch training, unweighted BCE, AdamW, and three paired seeds. The "
            "row-level control reproduces class-interleaved example ordering. The grouped condition "
            "keeps every selected example from a base task in one indivisible coding block. A single "
            "full-pool probe pair per seed supplies the shared `L_final` for both orderings.\n\n"
        )
        file.write("## Per Seed\n\n")
        file.write(
            "| Ordering | Seed | L_preq step 1 | L_preq step 16 | S step 1 | S step 16 | S1/S16 |\n"
        )
        file.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in per_seed:
            file.write(
                f"| {row['ordering']} | {row['seed']} | {row['L_preq_step1_bits']:.3f} | "
                f"{row['L_preq_step16_bits']:.3f} | {row['S_preq_step1_bits']:.3f} | "
                f"{row['S_preq_step16_bits']:.3f} | {row['S_step1_over_S_step16']:.6f} |\n"
            )
        file.write("\n## Mean +/- Sample Std\n\n")
        file.write(
            "| Ordering | L_preq step 1 | L_preq step 16 | S step 1 | S step 16 | S1/S16 |\n"
        )
        file.write("| --- | ---: | ---: | ---: | ---: | ---: |\n")
        for row in aggregate_rows:
            file.write(
                f"| {row['ordering']} | "
                f"{row['L_preq_step1_bits_mean']:.3f} +/- {row['L_preq_step1_bits_std']:.3f} | "
                f"{row['L_preq_step16_bits_mean']:.3f} +/- {row['L_preq_step16_bits_std']:.3f} | "
                f"{row['S_preq_step1_bits_mean']:.3f} +/- {row['S_preq_step1_bits_std']:.3f} | "
                f"{row['S_preq_step16_bits_mean']:.3f} +/- {row['S_preq_step16_bits_std']:.3f} | "
                f"{row['S_step1_over_S_step16_mean']:.6f} +/- "
                f"{row['S_step1_over_S_step16_std']:.6f} |\n"
            )
        file.write("\n## Ordering Effect\n\n")
        file.write("| Metric | Grouped minus row | Percent change |\n")
        file.write("| --- | ---: | ---: |\n")
        for row in comparisons:
            file.write(
                f"| {row['metric']} | {row['grouped_minus_row']:.6f} | "
                f"{row['percent_change']:.2f}% |\n"
            )
        file.write("\n## Diagnostics\n\n")
        file.write(
            f"Grouped train/encode task overlap was asserted to be zero at every boundary. "
            f"The largest grouped boundary displacement was {max_boundary_deviation} examples; "
            f"the largest grouped encoded-block class-rate deviation from 50% was "
            f"{100 * max_group_imbalance:.2f} percentage points. "
        )
        if max_group_imbalance > 0.10:
            file.write("This is flagged as substantial class imbalance. ")
        else:
            file.write("This does not cross the 10-point substantial-imbalance flag. ")
        if ratio_std > 0.10:
            file.write(
                f"Grouped S1/S16 seed variation is substantial (sample std={ratio_std:.4f}).\n"
            )
        else:
            file.write(
                f"Grouped S1/S16 seed variation is below the 0.10 flag (sample std={ratio_std:.4f}).\n"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--npz-path",
        default="data/arc1concept-aug-1000/probe_train_latents_post.npz",
    )
    parser.add_argument(
        "--data-dir",
        default="data/arc1concept-aug-1000/probe_train_subset_128",
    )
    parser.add_argument(
        "--identifiers-path",
        default="data/arc1concept-aug-1000/identifiers.json",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[1337, 1338, 1339])
    parser.add_argument("--balance-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument(
        "--output-dir", default="runs/arc/grouped_prequential_sensitivity"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs != 20:
        parser.error("This sensitivity experiment requires exactly 20 epochs")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")

    os.makedirs(args.output_dir, exist_ok=True)
    state_path = os.path.join(args.output_dir, "run_state.json")
    config = {
        "npz_path": os.path.abspath(args.npz_path),
        "npz_size": os.path.getsize(args.npz_path),
        "npz_mtime_ns": os.stat(args.npz_path).st_mtime_ns,
        "data_dir": os.path.abspath(args.data_dir),
        "seeds": args.seeds,
        "balance_seed": args.balance_seed,
        "fractions": FRACTIONS,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "architecture": "Linear(1024,112) -> ReLU -> Linear(112,1)",
        "steps": [1, 16],
    }
    state = {"config": config, "per_seed": [], "blocks": []}
    if args.resume and os.path.exists(state_path):
        with open(state_path, "r", encoding="utf-8") as file:
            state = json.load(file)
        if state["config"] != config:
            raise ValueError("Existing run_state.json does not match this configuration")

    completed_seeds = {
        int(row["seed"])
        for row in state["per_seed"]
        if row["ordering"] == "grouped_task"
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("Loading corrected balanced ARC coding pool...")
    step1, step16, labels_np, task_ids, selected = load_balanced_pool(
        args.npz_path, args.data_dir, args.identifiers_path, args.balance_seed
    )
    print(
        f"Pool: N={len(labels_np)}, positive={int(labels_np.sum())}, "
        f"negative={int(len(labels_np)-labels_np.sum())}, base_tasks={len(np.unique(task_ids))}"
    )
    x1 = torch.from_numpy(step1).to(device)
    x16 = torch.from_numpy(step16).to(device)
    labels = torch.from_numpy(labels_np).to(device)
    all_indices = np.arange(len(labels_np), dtype=np.int64)

    for seed in args.seeds:
        if seed in completed_seeds:
            print(f"Skipping completed seed {seed}")
            continue
        print("\n" + "=" * 82)
        print(f"SEED {seed}")
        print("=" * 82)
        print("Training shared full-pool probes...")
        full_seed = seed * 100 + len(FRACTIONS)
        full_model1, full_model16 = train_pair(
            x1, x16, labels, all_indices, args, full_seed
        )
        final = {
            1: codelength_bits(
                full_model1, x1, labels, all_indices, args.eval_batch_size
            ),
            16: codelength_bits(
                full_model16, x16, labels, all_indices, args.eval_batch_size
            ),
        }
        del full_model1, full_model16
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  L_final step1={final[1]:.3f} | step16={final[16]:.3f}")

        seed_rows = []
        seed_blocks = []
        for ordering, blocks in (
            ("row_level", row_blocks(labels_np, seed)),
            ("grouped_task", grouped_blocks(task_ids, labels_np, seed)),
        ):
            print(f"Running {ordering} ordering...")
            prequential, diagnostics = run_ordering(
                ordering, blocks, x1, x16, labels, task_ids, args, seed
            )
            seed_rows.append(
                summarize_seed(ordering, seed, prequential, final, len(labels_np))
            )
            seed_blocks.extend(diagnostics)

        state["per_seed"].extend(seed_rows)
        state["blocks"].extend(seed_blocks)
        state["selected_source_indices"] = selected.tolist()
        atomic_json(state_path, state)
        print(f"Saved completed seed {seed} to {state_path}")

    aggregate_rows = aggregate(state["per_seed"])
    comparisons = comparison_rows(aggregate_rows)
    diagnostic_rows = diagnostic_summary(state["blocks"])
    write_csv(os.path.join(args.output_dir, "block_diagnostics.csv"), state["blocks"])
    write_csv(os.path.join(args.output_dir, "per_seed_summary.csv"), state["per_seed"])
    write_csv(os.path.join(args.output_dir, "aggregate_summary.csv"), aggregate_rows)
    write_csv(os.path.join(args.output_dir, "ordering_comparison.csv"), comparisons)
    write_csv(os.path.join(args.output_dir, "diagnostic_summary.csv"), diagnostic_rows)
    write_markdown(
        os.path.join(args.output_dir, "README.md"),
        state["per_seed"],
        aggregate_rows,
        comparisons,
        diagnostic_rows,
    )
    atomic_json(
        os.path.join(args.output_dir, "results.json"),
        {
            **state,
            "aggregate": aggregate_rows,
            "comparison": comparisons,
            "diagnostic_summary": diagnostic_rows,
        },
    )

    print("\nFINAL COMPARISON (mean +/- sample std)")
    print("=" * 82)
    for row in aggregate_rows:
        print(
            f"{row['ordering']}: "
            f"Lpreq1={row['L_preq_step1_bits_mean']:.3f}+/-{row['L_preq_step1_bits_std']:.3f}, "
            f"Lpreq16={row['L_preq_step16_bits_mean']:.3f}+/-{row['L_preq_step16_bits_std']:.3f}, "
            f"S1={row['S_preq_step1_bits_mean']:.3f}+/-{row['S_preq_step1_bits_std']:.3f}, "
            f"S16={row['S_preq_step16_bits_mean']:.3f}+/-{row['S_preq_step16_bits_std']:.3f}, "
            f"S1/S16={row['S_step1_over_S_step16_mean']:.6f}+/-"
            f"{row['S_step1_over_S_step16_std']:.6f}"
        )


if __name__ == "__main__":
    main()
