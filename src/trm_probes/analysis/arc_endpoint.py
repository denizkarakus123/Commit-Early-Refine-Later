"""Compute grouped conditional prequential gain for [z1; z16] on ARC."""

import argparse
import csv
import gc
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from trm_probes.analysis.arc_blocks import (
    atomic_json,
    codelength_bits,
    grouped_blocks,
    load_balanced_pool,
    write_csv,
)
from trm_probes.analysis.prequential import LegacyMLP112, set_seed


def train_model(features, labels, train_indices, config, paired_seed):
    set_seed(paired_seed)
    model = LegacyMLP112(input_dim=features.shape[1]).to(features.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    train_indices = torch.as_tensor(train_indices, dtype=torch.long)
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(paired_seed + epoch)
        epoch_order = torch.randperm(len(train_indices), generator=generator)
        for start in range(0, len(train_indices), config["batch_size"]):
            positions = epoch_order[start : start + config["batch_size"]]
            indices = train_indices.index_select(0, positions).to(features.device)
            logits = model(features.index_select(0, indices))
            loss = F.binary_cross_entropy_with_logits(
                logits, labels.index_select(0, indices)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.eval()
    return model


def aggregate(rows):
    metrics = [
        "h1_L_preq_bits",
        "h1_S_preq_bits",
        "h1_h16_L_preq_bits",
        "h1_h16_L_final_bits",
        "h1_h16_S_preq_bits",
        "delta_L_preq_bits",
        "delta_L_preq_bits_per_example",
        "delta_S_preq_bits",
        "delta_S_preq_bits_per_example",
    ]
    output = {"num_seeds": len(rows)}
    for metric in metrics:
        values = np.asarray([row[metric] for row in rows], dtype=float)
        output[f"{metric}_mean"] = values.mean()
        output[f"{metric}_std"] = values.std(ddof=1)
    return output


def write_markdown(path, per_seed, summary):
    with open(path, "w", encoding="utf-8") as file:
        file.write("# Grouped Conditional ARC Prequential Gain at Step 16\n\n")
        file.write(
            "This experiment compares `z1` against `[z1; z16]` using the exact corrected "
            "balanced ARC pool and whole-base-task coding blocks from the grouped sensitivity "
            "experiment. Fresh legacy MLP-112 probes (`Linear -> ReLU -> Linear`) train for "
            "20 fixed epochs on each preceding task prefix with unweighted BCE. No base task "
            "appears in both a training prefix and its next encoded block.\n\n"
        )
        file.write(
            "`delta_L_preq = L_preq(S|z1) - L_preq(S|z1,z16)` and "
            "`delta_S_preq = S_preq(S|z1) - S_preq(S|z1,z16)`.\n\n"
        )
        file.write(
            "| Seed | L_preq(z1) | L_preq(z1,z16) | S(z1) | S(z1,z16) | Delta L | Delta S |\n"
        )
        file.write("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in per_seed:
            file.write(
                f"| {row['seed']} | {row['h1_L_preq_bits']:.3f} | "
                f"{row['h1_h16_L_preq_bits']:.3f} | {row['h1_S_preq_bits']:.3f} | "
                f"{row['h1_h16_S_preq_bits']:.3f} | {row['delta_L_preq_bits']:.3f} | "
                f"{row['delta_S_preq_bits']:.3f} |\n"
            )
        file.write("\n## Mean +/- Sample Std\n\n")
        file.write(
            f"- Delta L_preq: {summary['delta_L_preq_bits_mean']:.3f} +/- "
            f"{summary['delta_L_preq_bits_std']:.3f} bits "
            f"({summary['delta_L_preq_bits_per_example_mean']:.6f} +/- "
            f"{summary['delta_L_preq_bits_per_example_std']:.6f} bits/example).\n"
        )
        file.write(
            f"- Delta S_preq: {summary['delta_S_preq_bits_mean']:.3f} +/- "
            f"{summary['delta_S_preq_bits_std']:.3f} bits "
            f"({summary['delta_S_preq_bits_per_example_mean']:.6f} +/- "
            f"{summary['delta_S_preq_bits_per_example_std']:.6f} bits/example).\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sensitivity-dir",
        default="results/arc/grouped_prequential_sensitivity",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/arc/grouped_conditional_prequential_t16",
    )
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    sensitivity_state_path = os.path.join(args.sensitivity_dir, "run_state.json")
    with open(sensitivity_state_path, "r", encoding="utf-8") as file:
        sensitivity = json.load(file)
    config = sensitivity["config"]
    required = {
        "epochs": 20,
        "architecture": "Linear(1024,112) -> ReLU -> Linear(112,1)",
        "steps": [1, 16],
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(
                f"Sensitivity configuration mismatch for {key}: "
                f"expected {expected!r}, got {config.get(key)!r}"
            )

    baseline_by_seed = {
        int(row["seed"]): row
        for row in sensitivity["per_seed"]
        if row["ordering"] == "grouped_task"
    }
    seeds = [int(seed) for seed in config["seeds"]]
    if set(baseline_by_seed) != set(seeds):
        raise ValueError("Grouped baseline is incomplete")

    data_root = os.path.dirname(config["data_dir"])
    identifiers_path = os.path.join(data_root, "identifiers.json")
    step1, step16, labels_np, task_ids, selected = load_balanced_pool(
        config["npz_path"],
        config["data_dir"],
        identifiers_path,
        config["balance_seed"],
    )
    if selected.tolist() != sensitivity["selected_source_indices"]:
        raise ValueError("Reconstructed balanced coding pool differs from sensitivity run")

    os.makedirs(args.output_dir, exist_ok=True)
    state_path = os.path.join(args.output_dir, "run_state.json")
    run_config = {
        "source_sensitivity_state": os.path.abspath(sensitivity_state_path),
        "source_sensitivity_mtime_ns": os.stat(sensitivity_state_path).st_mtime_ns,
        "seeds": seeds,
        "balance_seed": config["balance_seed"],
        "fractions": config["fractions"],
        "epochs": config["epochs"],
        "batch_size": config["batch_size"],
        "lr": config["lr"],
        "weight_decay": config["weight_decay"],
        "condition": "[z1; z16]",
    }
    state = {"config": run_config, "per_seed": [], "blocks": []}
    if args.resume and os.path.exists(state_path):
        with open(state_path, "r", encoding="utf-8") as file:
            state = json.load(file)
        if state["config"] != run_config:
            raise ValueError("Existing conditional run state has a different configuration")
    completed = {int(row["seed"]) for row in state["per_seed"]}

    pair = np.concatenate([step1, step16], axis=1).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = torch.from_numpy(pair).to(device)
    labels = torch.from_numpy(labels_np).to(device)
    all_indices = np.arange(len(labels_np), dtype=np.int64)
    print(
        f"Device: {device} | N={len(labels_np)} | tasks={len(np.unique(task_ids))} | "
        "condition=[z1; z16]"
    )

    source_block_rows = sensitivity["blocks"]
    for seed in seeds:
        if seed in completed:
            print(f"Skipping completed seed {seed}")
            continue
        print("\n" + "=" * 80)
        print(f"SEED {seed}")
        print("=" * 80)
        blocks = grouped_blocks(task_ids, labels_np, seed)
        expected_sizes = [
            int(row["encode_examples"])
            for row in source_block_rows
            if row["ordering"] == "grouped_task" and int(row["seed"]) == seed
        ]
        if [len(block) for block in blocks] != expected_sizes:
            raise ValueError(f"Seed {seed}: reconstructed block sizes differ from baseline")

        prequential = float(len(blocks[0]))
        block_rows = []
        for block_index, encode_indices in enumerate(blocks):
            train_indices = (
                np.concatenate(blocks[:block_index])
                if block_index
                else np.empty(0, dtype=np.int64)
            )
            overlap = set(task_ids[train_indices]).intersection(task_ids[encode_indices])
            if overlap:
                raise AssertionError(
                    f"Seed {seed}, block {block_index}: grouped task overlap detected"
                )
            if block_index == 0:
                cost = float(len(encode_indices))
            else:
                paired_seed = seed * 100 + block_index
                print(
                    f"Block {block_index}: train={len(train_indices)}, "
                    f"encode={len(encode_indices)}, overlap=0"
                )
                model = train_model(
                    features, labels, train_indices, config, paired_seed
                )
                cost = codelength_bits(
                    model,
                    features,
                    labels,
                    encode_indices,
                    args.eval_batch_size,
                )
                prequential += cost
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"  [z1; z16]={cost:.3f} bits")
            positives = int(labels_np[encode_indices].sum())
            block_rows.append(
                {
                    "seed": seed,
                    "block": block_index,
                    "train_examples": len(train_indices),
                    "train_base_tasks": len(set(task_ids[train_indices])),
                    "encode_examples": len(encode_indices),
                    "encode_base_tasks": len(set(task_ids[encode_indices])),
                    "encode_positives": positives,
                    "encode_negatives": len(encode_indices) - positives,
                    "encode_positive_fraction": positives / len(encode_indices),
                    "train_encode_task_overlap": len(overlap),
                    "h1_h16_block_bits": cost,
                    "h1_h16_block_bits_per_example": cost / len(encode_indices),
                    "encoder": (
                        "uniform_0.5" if block_index == 0 else "fixed_epoch_prefix_probe"
                    ),
                }
            )

        print("Training full-pool [z1; z16] probe...")
        full_seed = seed * 100 + len(config["fractions"])
        full_model = train_model(features, labels, all_indices, config, full_seed)
        final = codelength_bits(
            full_model, features, labels, all_indices, args.eval_batch_size
        )
        del full_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        pair_surplus = prequential - final
        baseline = baseline_by_seed[seed]
        delta_l = baseline["L_preq_step1_bits"] - prequential
        delta_s = baseline["S_preq_step1_bits"] - pair_surplus
        row = {
            "seed": seed,
            "num_examples": len(labels_np),
            "h1_L_preq_bits": baseline["L_preq_step1_bits"],
            "h1_L_final_bits": baseline["L_final_step1_bits"],
            "h1_S_preq_bits": baseline["S_preq_step1_bits"],
            "h1_h16_L_preq_bits": prequential,
            "h1_h16_L_final_bits": final,
            "h1_h16_S_preq_bits": pair_surplus,
            "delta_L_preq_bits": delta_l,
            "delta_L_preq_bits_per_example": delta_l / len(labels_np),
            "delta_S_preq_bits": delta_s,
            "delta_S_preq_bits_per_example": delta_s / len(labels_np),
        }
        state["per_seed"].append(row)
        state["blocks"].extend(block_rows)
        atomic_json(state_path, state)
        print(
            f"Seed {seed}: Lpreq pair={prequential:.3f}, S pair={pair_surplus:.3f}, "
            f"delta L={delta_l:.3f}, delta S={delta_s:.3f}"
        )

    summary = aggregate(state["per_seed"])
    per_seed_path = os.path.join(args.output_dir, "per_seed_summary.csv")
    block_path = os.path.join(args.output_dir, "block_diagnostics.csv")
    aggregate_path = os.path.join(args.output_dir, "aggregate_summary.csv")
    write_csv(per_seed_path, state["per_seed"])
    write_csv(block_path, state["blocks"])
    write_csv(aggregate_path, [summary])
    write_markdown(
        os.path.join(args.output_dir, "README.md"), state["per_seed"], summary
    )
    atomic_json(
        os.path.join(args.output_dir, "results.json"),
        {**state, "aggregate": summary},
    )
    print("\nGROUPED CONDITIONAL RESULT (mean +/- sample std)")
    print("=" * 80)
    print(
        f"Delta L_preq = {summary['delta_L_preq_bits_mean']:.3f} +/- "
        f"{summary['delta_L_preq_bits_std']:.3f} bits "
        f"({summary['delta_L_preq_bits_per_example_mean']:.6f} +/- "
        f"{summary['delta_L_preq_bits_per_example_std']:.6f} bits/example)"
    )
    print(
        f"Delta S_preq = {summary['delta_S_preq_bits_mean']:.3f} +/- "
        f"{summary['delta_S_preq_bits_std']:.3f} bits "
        f"({summary['delta_S_preq_bits_per_example_mean']:.6f} +/- "
        f"{summary['delta_S_preq_bits_per_example_std']:.6f} bits/example)"
    )


if __name__ == "__main__":
    main()
