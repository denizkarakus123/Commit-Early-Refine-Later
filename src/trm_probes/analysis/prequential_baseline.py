import argparse
import csv
import gc
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from trm_probes.analysis.prequential import FRACTIONS, TASKS, LegacyMLP112, set_seed
from trm_probes.analysis.prequential_order import load_balanced_pool, paired_balanced_order


class NormalizedReLUMLP112(nn.Module):
    def __init__(self, input_dim=1024, dropout=0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 112),
            nn.LayerNorm(112),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(112, 1),
        )

    def forward(self, features):
        return self.layers(features).squeeze(-1)


def build_model(args, input_dim):
    if args.architecture == "legacy_relu":
        return LegacyMLP112(input_dim=input_dim)
    return NormalizedReLUMLP112(input_dim=input_dim, dropout=args.dropout)


def architecture_description(args):
    if args.architecture == "legacy_relu":
        return "Linear(1024,112) -> ReLU -> Linear(112,1)"
    return (
        "Linear(1024,112) -> LayerNorm(112) -> ReLU -> "
        f"Dropout({args.dropout:g}) -> Linear(112,1)"
    )


def make_boundaries(num_examples):
    boundaries = [int(round(fraction * num_examples)) for fraction in FRACTIONS]
    boundaries[-1] = num_examples
    if boundaries[0] <= 0 or any(right <= left for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError(f"Invalid boundaries for N={num_examples}: {boundaries}")
    return boundaries


def train_fixed_pair(x1, x15, labels, train_end, args, paired_seed):
    set_seed(paired_seed)
    model1 = build_model(args, input_dim=x1.shape[1]).to(x1.device)
    set_seed(paired_seed)
    model15 = build_model(args, input_dim=x15.shape[1]).to(x15.device)
    optimizer1 = torch.optim.AdamW(model1.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    optimizer15 = torch.optim.AdamW(model15.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    for epoch in range(1, args.epochs + 1):
        model1.train()
        model15.train()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(paired_seed + epoch)
        epoch_order = torch.randperm(train_end, generator=generator)
        for start in range(0, train_end, args.batch_size):
            indices = epoch_order[start:start + args.batch_size].to(x1.device)
            y_batch = labels.index_select(0, indices)
            logits1 = model1(x1.index_select(0, indices))
            logits15 = model15(x15.index_select(0, indices))
            loss1 = F.binary_cross_entropy_with_logits(logits1, y_batch)
            loss15 = F.binary_cross_entropy_with_logits(logits15, y_batch)

            optimizer1.zero_grad(set_to_none=True)
            optimizer15.zero_grad(set_to_none=True)
            (loss1 + loss15).backward()
            torch.nn.utils.clip_grad_norm_(model1.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(model15.parameters(), 1.0)
            optimizer1.step()
            optimizer15.step()

    model1.eval()
    model15.eval()
    return model1, model15


def codelength_bits(model, features, labels, start, end, batch_size):
    total_nats = 0.0
    model.eval()
    with torch.no_grad():
        for batch_start in range(start, end, batch_size):
            batch_end = min(batch_start + batch_size, end)
            logits = model(features[batch_start:batch_end])
            total_nats += F.binary_cross_entropy_with_logits(
                logits,
                labels[batch_start:batch_end],
                reduction="sum",
            ).item()
    return total_nats / math.log(2.0)


def run_task_seed(task, pool, seed, args, device):
    step1, step15, pool_labels = pool
    order = paired_balanced_order(pool_labels, seed)
    x1 = torch.from_numpy(step1[order]).to(device)
    x15 = torch.from_numpy(step15[order]).to(device)
    labels = torch.from_numpy(pool_labels[order]).to(device)
    num_examples = len(labels)
    boundaries = make_boundaries(num_examples)

    print("\n" + "=" * 82)
    print(f"{task.upper()} | paired ordering/model seed {seed} | N={num_examples}")
    print("=" * 82)
    print(f"Boundaries: {boundaries}")

    prequential = {1: float(boundaries[0]), 15: float(boundaries[0])}
    block_rows = []
    for step in (1, 15):
        block_rows.append({
            "task": task,
            "seed": seed,
            "step": step,
            "block": 0,
            "train_examples": 0,
            "encode_start": 0,
            "encode_end": boundaries[0],
            "encode_examples": boundaries[0],
            "epochs": 0,
            "block_codelength_bits": float(boundaries[0]),
            "block_bits_per_example": 1.0,
            "encoder": "uniform_0.5",
        })

    for block_index in range(1, len(boundaries)):
        train_end = boundaries[block_index - 1]
        encode_end = boundaries[block_index]
        paired_seed = seed * 100 + block_index
        print(f"Block {block_index}: train=[0:{train_end}], encode=[{train_end}:{encode_end}]")
        model1, model15 = train_fixed_pair(x1, x15, labels, train_end, args, paired_seed)
        costs = {
            1: codelength_bits(model1, x1, labels, train_end, encode_end, args.eval_batch_size),
            15: codelength_bits(model15, x15, labels, train_end, encode_end, args.eval_batch_size),
        }
        for step in (1, 15):
            prequential[step] += costs[step]
            block_rows.append({
                "task": task,
                "seed": seed,
                "step": step,
                "block": block_index,
                "train_examples": train_end,
                "encode_start": train_end,
                "encode_end": encode_end,
                "encode_examples": encode_end - train_end,
                "epochs": args.epochs,
                "block_codelength_bits": costs[step],
                "block_bits_per_example": costs[step] / (encode_end - train_end),
                "encoder": "fixed_epoch_prefix_probe",
            })
        print(f"  step1={costs[1]:.3f} bits | step15={costs[15]:.3f} bits")
        del model1, model15
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("Training fixed-epoch full probes on the complete balanced pool...")
    full_seed = seed * 100 + len(boundaries)
    full_model1, full_model15 = train_fixed_pair(
        x1,
        x15,
        labels,
        num_examples,
        args,
        full_seed,
    )
    final = {
        1: codelength_bits(full_model1, x1, labels, 0, num_examples, args.eval_batch_size),
        15: codelength_bits(full_model15, x15, labels, 0, num_examples, args.eval_batch_size),
    }
    surplus = {step: prequential[step] - final[step] for step in (1, 15)}
    if math.isclose(surplus[15], 0.0, abs_tol=1e-12):
        raise ZeroDivisionError(f"{task}, seed {seed}: S_step15 is zero")
    ratio = surplus[1] / surplus[15]

    per_seed_rows = []
    for step in (1, 15):
        per_seed_rows.append({
            "task": task,
            "seed": seed,
            "step": step,
            "num_examples": num_examples,
            "L_preq_bits": prequential[step],
            "L_preq_bits_per_example": prequential[step] / num_examples,
            "L_final_bits": final[step],
            "L_final_bits_per_example": final[step] / num_examples,
            "S_preq_bits": surplus[step],
            "S_preq_bits_per_example": surplus[step] / num_examples,
            "S_step1_over_S_step15": ratio,
        })

    print(f"step 1:  L_preq={prequential[1]:.3f}, L_final={final[1]:.3f}, S={surplus[1]:.3f}")
    print(f"step 15: L_preq={prequential[15]:.3f}, L_final={final[15]:.3f}, S={surplus[15]:.3f}")
    print(f"S_step1 / S_step15 = {ratio:.6f}")
    del full_model1, full_model15, x1, x15, labels
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return block_rows, per_seed_rows, boundaries


def aggregate(per_seed_rows):
    aggregate_rows = []
    for task in sorted({row["task"] for row in per_seed_rows}):
        task_rows = [row for row in per_seed_rows if row["task"] == task]
        ratios_by_seed = {row["seed"]: row["S_step1_over_S_step15"] for row in task_rows}
        ratio_values = np.array([ratios_by_seed[seed] for seed in sorted(ratios_by_seed)], dtype=float)
        for step in (1, 15):
            rows = [row for row in task_rows if row["step"] == step]
            result = {"task": task, "step": step, "num_seeds": len(rows)}
            for metric in ("L_preq_bits", "L_final_bits", "S_preq_bits"):
                values = np.array([row[metric] for row in rows], dtype=float)
                result[f"{metric}_mean"] = values.mean()
                result[f"{metric}_std"] = values.std(ddof=1)
            result["S_step1_over_S_step15_mean"] = ratio_values.mean()
            result["S_step1_over_S_step15_std"] = ratio_values.std(ddof=1)
            aggregate_rows.append(result)
    return aggregate_rows


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, per_seed_rows, aggregate_rows, args):
    with open(path, "w", encoding="utf-8") as file:
        file.write("# Balanced Fixed-Epoch Prequential Coding\n\n")
        file.write(
            f"MLP-112 probes (`{architecture_description(args)}`) were trained at outer steps 1 and 15 "
            f"on fixed balanced {' and '.join(task.upper() for task in args.tasks)} pools. "
            "Each seed used one class-interleaved order shared by "
            "both probes. Every prefix probe trained for exactly 20 epochs on the complete available prefix "
            "and encoded only the next block. Full probes trained for 20 epochs on the complete pool and were "
            "evaluated on that same pool. No validation split or checkpoint selection was used.\n\n"
        )
        file.write(
            f"Seeds: {', '.join(map(str, args.seeds))}. Fractions: {', '.join(f'{v:.0%}' for v in FRACTIONS)}. "
            f"Batch size: {args.batch_size}; AdamW (`lr={args.lr:g}`, `weight_decay={args.weight_decay:g}`). "
            "Training and coding used unweighted BCE; coding costs are summed `BCEWithLogitsLoss / ln(2)` "
            "on raw logits. `S_preq = L_preq - L_final`.\n\n"
        )
        file.write("## Per Seed\n\n")
        file.write("| Task | Seed | Step | L_preq | L_final | S_preq | S1 / S15 |\n")
        file.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in per_seed_rows:
            file.write(
                f"| {row['task']} | {row['seed']} | {row['step']} | {row['L_preq_bits']:.3f} | "
                f"{row['L_final_bits']:.3f} | {row['S_preq_bits']:.3f} | "
                f"{row['S_step1_over_S_step15']:.6f} |\n"
            )
        file.write("\n## Mean +/- Std\n\n")
        file.write("| Task | Step | L_preq | L_final | S_preq | S1 / S15 |\n")
        file.write("| --- | ---: | ---: | ---: | ---: | ---: |\n")
        for row in aggregate_rows:
            file.write(
                f"| {row['task']} | {row['step']} | "
                f"{row['L_preq_bits_mean']:.3f} +/- {row['L_preq_bits_std']:.3f} | "
                f"{row['L_final_bits_mean']:.3f} +/- {row['L_final_bits_std']:.3f} | "
                f"{row['S_preq_bits_mean']:.3f} +/- {row['S_preq_bits_std']:.3f} | "
                f"{row['S_step1_over_S_step15_mean']:.6f} +/- {row['S_step1_over_S_step15_std']:.6f} |\n"
            )


def main():
    parser = argparse.ArgumentParser(description="Fixed-20-epoch balanced prequential coding for ARC and Sudoku MLP-112 probes.")
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=sorted(TASKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1337, 1338, 1339])
    parser.add_argument("--balance-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument(
        "--architecture",
        choices=["legacy_relu", "normalized_relu_dropout"],
        default="legacy_relu",
    )
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--output-dir", default="runs/prequential_mlp112_balanced_fixed20")
    args = parser.parse_args()

    if args.epochs != 20:
        parser.error("This experiment requires exactly --epochs 20")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be unique")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Architecture: {architecture_description(args)}; fixed 20 epochs; unweighted BCE")
    pools = {task: load_balanced_pool(TASKS[task], args.balance_seed) for task in args.tasks}
    all_blocks = []
    all_per_seed = []
    boundaries = {}
    pool_sizes = {task: len(pool[2]) for task, pool in pools.items()}
    for task, size in pool_sizes.items():
        print(f"Balanced {task} pool: {size} examples")

    for task in args.tasks:
        for seed in args.seeds:
            block_rows, per_seed_rows, task_boundaries = run_task_seed(task, pools[task], seed, args, device)
            all_blocks.extend(block_rows)
            all_per_seed.extend(per_seed_rows)
            boundaries[f"{task}_{seed}"] = task_boundaries

    aggregate_rows = aggregate(all_per_seed)
    os.makedirs(args.output_dir, exist_ok=True)
    blocks_csv = os.path.join(args.output_dir, "blockwise_losses.csv")
    per_seed_csv = os.path.join(args.output_dir, "per_seed_summary.csv")
    aggregate_csv = os.path.join(args.output_dir, "aggregate_summary.csv")
    results_json = os.path.join(args.output_dir, "results.json")
    markdown_path = os.path.join(args.output_dir, "PREQUENTIAL_CODELENGTH.md")
    write_csv(blocks_csv, all_blocks)
    write_csv(per_seed_csv, all_per_seed)
    write_csv(aggregate_csv, aggregate_rows)
    with open(results_json, "w", encoding="utf-8") as file:
        json.dump({
            "seeds": args.seeds,
            "balance_seed": args.balance_seed,
            "pool_sizes": pool_sizes,
            "fractions": FRACTIONS,
            "boundaries": boundaries,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "architecture": args.architecture,
            "architecture_description": architecture_description(args),
            "dropout": args.dropout if args.architecture == "normalized_relu_dropout" else 0.0,
            "training_loss": "unweighted_bce_with_logits",
            "checkpoint_selection": "none_fixed_20_epochs",
            "L_final_evaluation": "complete_training_pool",
            "blockwise": all_blocks,
            "per_seed": all_per_seed,
            "aggregate": aggregate_rows,
        }, file, indent=2)
        file.write("\n")
    write_markdown(markdown_path, all_per_seed, aggregate_rows, args)

    print("\n" + "=" * 82)
    print("AGGREGATE RESULTS (mean +/- sample std)")
    print("=" * 82)
    for row in aggregate_rows:
        print(
            f"{row['task']} step {row['step']}: "
            f"L_preq={row['L_preq_bits_mean']:.3f}+/-{row['L_preq_bits_std']:.3f}, "
            f"L_final={row['L_final_bits_mean']:.3f}+/-{row['L_final_bits_std']:.3f}, "
            f"S={row['S_preq_bits_mean']:.3f}+/-{row['S_preq_bits_std']:.3f}, "
            f"S1/S15={row['S_step1_over_S_step15_mean']:.6f}+/-{row['S_step1_over_S_step15_std']:.6f}"
        )
    print(f"Saved: {os.path.abspath(blocks_csv)}")
    print(f"Saved: {os.path.abspath(per_seed_csv)}")
    print(f"Saved: {os.path.abspath(aggregate_csv)}")
    print(f"Saved: {os.path.abspath(markdown_path)}")


if __name__ == "__main__":
    main()
