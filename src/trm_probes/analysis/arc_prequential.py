"""Grouped ARC conditional prequential sweep for semantic steps 2 through 16."""

import argparse
import csv
import gc
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
    }
)

from trm_probes.analysis.arc_outcomes import load_base_task_ids
from trm_probes.analysis.arc_blocks import (
    atomic_json,
    grouped_blocks,
    write_csv,
)
from trm_probes.analysis.sudoku_prequential import (
    VectorizedMLP112,
    clip_per_model_grad_norm,
)


STEPS = list(range(2, 17))


def read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_outer_pool(npz_path, data_dir, identifiers_path, selected):
    with np.load(npz_path) as data:
        if not np.array_equal(data["outer_step_numbers"], np.arange(1, 17)):
            raise ValueError("Expected corrected post-update outer steps 1 through 16")
        labels_all = data["raw_accuracies"].max(axis=1).astype(np.float32)
        labels = labels_all[selected]
        zl = data["raw_latents_L"]
        num_steps, latent_dim = zl.shape[1:]
        outer = np.empty(
            (len(selected), num_steps, latent_dim * 2), dtype=np.float32
        )
        outer[:, :, :latent_dim] = zl[selected]
        del zl
        zh = data["raw_latents_H"]
        outer[:, :, latent_dim:] = zh[selected]
        del zh
    all_task_ids = load_base_task_ids(
        data_dir, identifiers_path, num_samples=len(labels_all)
    )
    task_ids = all_task_ids[selected]
    if int(labels.sum()) * 2 != len(labels):
        raise ValueError("Reconstructed coding pool is not balanced")
    return outer, labels, task_ids


def pair_batch(outer, indices, step_indices):
    batch = outer.index_select(0, indices)
    h1 = batch[:, 0, :]
    ht = batch.index_select(1, step_indices).permute(1, 0, 2)
    h1 = h1.unsqueeze(0).expand(len(step_indices), -1, -1)
    return torch.cat([h1, ht], dim=-1)


def train_vectorized(outer, labels, train_indices, step_indices, config, seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = VectorizedMLP112(
        len(step_indices), input_dim=outer.shape[2] * 2, seed=seed
    ).to(outer.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    train_indices = torch.as_tensor(train_indices, dtype=torch.long)
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed + epoch)
        order = torch.randperm(len(train_indices), generator=generator)
        for start in range(0, len(train_indices), config["batch_size"]):
            positions = order[start : start + config["batch_size"]]
            indices = train_indices.index_select(0, positions).to(outer.device)
            logits = model(pair_batch(outer, indices, step_indices))
            targets = labels.index_select(0, indices).unsqueeze(0).expand_as(logits)
            losses = F.binary_cross_entropy_with_logits(
                logits, targets, reduction="none"
            ).mean(dim=1)
            optimizer.zero_grad(set_to_none=True)
            losses.sum().backward()
            clip_per_model_grad_norm(model, 1.0)
            optimizer.step()
    model.eval()
    return model


def codelengths(model, outer, labels, indices, step_indices, batch_size):
    indices = torch.as_tensor(indices, dtype=torch.long)
    totals = torch.zeros(len(step_indices), dtype=torch.float64)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size].to(outer.device)
            logits = model(pair_batch(outer, batch_indices, step_indices))
            targets = labels.index_select(0, batch_indices).unsqueeze(0).expand_as(
                logits
            )
            totals += (
                F.binary_cross_entropy_with_logits(
                    logits, targets, reduction="none"
                )
                .sum(dim=1)
                .detach()
                .cpu()
                .double()
            )
    return (totals / math.log(2.0)).numpy()


def aggregate(per_seed_rows):
    metrics = [
        "h1_L_preq_bits",
        "h1_L_final_bits",
        "h1_S_preq_bits",
        "h1_ht_L_preq_bits",
        "h1_ht_L_final_bits",
        "h1_ht_S_preq_bits",
        "delta_L_preq_bits",
        "delta_L_preq_bits_per_example",
        "delta_S_preq_bits",
        "delta_S_preq_bits_per_example",
    ]
    rows = []
    for step in STEPS:
        selected = [row for row in per_seed_rows if row["step_t_index"] == step]
        output = {
            "dataset": "arc",
            "step_t_index": step,
            "num_seeds": len(selected),
            "coding_pool_examples": int(selected[0]["num_examples"]),
        }
        for metric in metrics:
            values = np.asarray([row[metric] for row in selected], dtype=float)
            output[f"{metric}_mean"] = values.mean()
            output[f"{metric}_std"] = values.std(ddof=1)
        rows.append(output)
    return rows


def add_predictive_information(aggregate_rows, predictive_path):
    predictive = {
        int(row["step_t_index"]): row
        for row in read_csv(predictive_path)
        if row["dataset"] == "arc"
    }
    if set(predictive) != set(STEPS):
        raise ValueError("Predictive-information table must contain ARC steps 2 through 16")
    combined = []
    for row in aggregate_rows:
        source = predictive[row["step_t_index"]]
        combined.append(
            {
                **row,
                "heldout_test_examples": int(source["test_examples"]),
                "predictive_information_gain_bits_per_example_mean": float(
                    source["delta_I_bits_per_example_mean"]
                ),
                "predictive_information_gain_bits_per_example_std": float(
                    source["delta_I_bits_per_example_std"]
                ),
            }
        )
    return combined


def plot_curve(rows, value_key, color, marker, path):
    steps = np.asarray([row["step_t_index"] for row in rows])
    values = np.asarray([row[value_key] for row in rows])
    fig, ax = plt.subplots(figsize=(2.4, 1.4), constrained_layout=True)
    ax.axhline(0.0, color="#657184", linestyle="--", linewidth=0.8)
    ax.plot(
        steps,
        values,
        color=color,
        marker=marker,
        linewidth=1.5,
        markersize=3.5,
    )
    ax.set_xticks(np.arange(2, 17, 2))
    ax.set_xlabel("Outer step t")
    ax.set_ylabel("Gain (bits/ex.)")
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    fig.savefig(path, dpi=180)
    fig.savefig(os.path.splitext(path)[0] + ".pdf")
    plt.close(fig)


def write_markdown(path, rows, endpoint_difference):
    with open(path, "w", encoding="utf-8") as file:
        file.write("# Grouped Conditional ARC Prequential Sweep\n\n")
        file.write(
            "The corrected balanced ARC pool is partitioned into whole-base-task blocks. "
            "For each semantic outer step `t=2..16`, fixed-20-epoch MLP-112 probes compare "
            "`z1` with `[z1; zt]`. Training uses unweighted BCE and the exact grouped baseline "
            "from the endpoint sensitivity experiment. Held-out predictive information is "
            "reused from the existing base-task-isolated three-seed experiment.\n\n"
        )
        file.write(
            "| Step | Predictive information | Delta L_preq | Delta S_preq |\n"
        )
        file.write("| ---: | ---: | ---: | ---: |\n")
        for row in rows:
            file.write(
                f"| {row['step_t_index']} | "
                f"{row['predictive_information_gain_bits_per_example_mean']:.6f} | "
                f"{row['delta_L_preq_bits_per_example_mean']:.6f} +/- "
                f"{row['delta_L_preq_bits_per_example_std']:.6f} | "
                f"{row['delta_S_preq_bits_per_example_mean']:.6f} +/- "
                f"{row['delta_S_preq_bits_per_example_std']:.6f} |\n"
            )
        file.write(
            f"\nThe vectorized step-16 result differs from the independent endpoint run by "
            f"at most {endpoint_difference:.6g} bits across the checked aggregate metrics.\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-path")
    parser.add_argument("--data-dir")
    parser.add_argument(
        "--sensitivity-dir",
        default="results/arc/grouped_prequential_sensitivity",
    )
    parser.add_argument(
        "--endpoint-dir",
        default="results/arc/grouped_conditional_prequential_t16",
    )
    parser.add_argument(
        "--predictive-csv",
        default=(
            "results/conditional_gain_tables_3seed/"
            "conditional_predictive_information_gain.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="runs/arc/grouped_conditional_prequential_all_steps",
    )
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    with open(
        os.path.join(args.sensitivity_dir, "run_state.json"),
        "r",
        encoding="utf-8",
    ) as file:
        sensitivity = json.load(file)
    config = sensitivity["config"]
    if args.npz_path:
        config["npz_path"] = args.npz_path
    if args.data_dir:
        config["data_dir"] = args.data_dir
    seeds = [int(seed) for seed in config["seeds"]]
    if config["steps"] != [1, 16] or config["epochs"] != 20:
        raise ValueError("The grouped sensitivity source is not the required protocol")
    baseline = {
        int(row["seed"]): row
        for row in sensitivity["per_seed"]
        if row["ordering"] == "grouped_task"
    }
    selected = np.asarray(sensitivity["selected_source_indices"], dtype=np.int64)
    data_root = os.path.dirname(config["data_dir"])
    print("Loading all corrected ARC outer representations...")
    outer_np, labels_np, task_ids = load_outer_pool(
        config["npz_path"],
        config["data_dir"],
        os.path.join(data_root, "identifiers.json"),
        selected,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outer = torch.from_numpy(outer_np).to(device)
    del outer_np
    labels = torch.from_numpy(labels_np).to(device)
    step_indices = torch.tensor([step - 1 for step in STEPS], device=device)
    all_indices = np.arange(len(labels_np), dtype=np.int64)
    print(
        f"Device: {device} | N={len(labels_np)} | tasks={len(np.unique(task_ids))} | "
        f"steps={STEPS[0]}..{STEPS[-1]}"
    )

    os.makedirs(args.output_dir, exist_ok=True)
    progress_dir = os.path.join(args.output_dir, "progress")
    os.makedirs(progress_dir, exist_ok=True)
    all_blocks = []
    all_per_seed = []
    source_blocks = sensitivity["blocks"]
    for seed in seeds:
        blocks = grouped_blocks(task_ids, labels_np, seed)
        expected_sizes = [
            int(row["encode_examples"])
            for row in source_blocks
            if row["ordering"] == "grouped_task" and int(row["seed"]) == seed
        ]
        if [len(block) for block in blocks] != expected_sizes:
            raise ValueError(f"Seed {seed}: grouped boundaries differ from baseline")
        progress_path = os.path.join(progress_dir, f"seed_{seed}.json")
        run_config = {
            "seed": seed,
            "selected_count": len(selected),
            "selected_source_indices": selected.tolist(),
            "block_sizes": expected_sizes,
            "steps": STEPS,
            "epochs": config["epochs"],
            "batch_size": config["batch_size"],
            "lr": config["lr"],
            "weight_decay": config["weight_decay"],
        }
        progress = {
            "config": run_config,
            "blocks": [
                {
                    "block": 0,
                    "costs": {str(step): float(len(blocks[0])) for step in STEPS},
                }
            ],
            "final": None,
        }
        if args.resume and os.path.exists(progress_path):
            with open(progress_path, "r", encoding="utf-8") as file:
                progress = json.load(file)
            if progress["config"] != run_config:
                raise ValueError(f"Seed {seed}: cached progress configuration mismatch")
        completed = {int(row["block"]) for row in progress["blocks"]}
        print("\n" + "=" * 82)
        print(f"SEED {seed}")
        print("=" * 82)
        for block_index in range(1, len(blocks)):
            if block_index in completed:
                print(f"Block {block_index}: reusing completed costs")
                continue
            train_indices = np.concatenate(blocks[:block_index])
            encode_indices = blocks[block_index]
            overlap = set(task_ids[train_indices]).intersection(task_ids[encode_indices])
            if overlap:
                raise AssertionError("Grouped train/encode task overlap detected")
            model_seed = seed * 100 + block_index
            print(
                f"Block {block_index}: train={len(train_indices)}, "
                f"encode={len(encode_indices)}, overlap=0"
            )
            model = train_vectorized(
                outer, labels, train_indices, step_indices, config, model_seed
            )
            costs = codelengths(
                model,
                outer,
                labels,
                encode_indices,
                step_indices,
                args.eval_batch_size,
            )
            progress["blocks"].append(
                {
                    "block": block_index,
                    "costs": {
                        str(step): float(cost)
                        for step, cost in zip(STEPS, costs)
                    },
                }
            )
            progress["blocks"].sort(key=lambda row: row["block"])
            atomic_json(progress_path, progress)
            print(f"  step2={costs[0]:.3f} | step16={costs[-1]:.3f} bits")
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if progress["final"] is None:
            print("Training full-pool vectorized probes...")
            model_seed = seed * 100 + len(blocks)
            model = train_vectorized(
                outer, labels, all_indices, step_indices, config, model_seed
            )
            costs = codelengths(
                model,
                outer,
                labels,
                all_indices,
                step_indices,
                args.eval_batch_size,
            )
            progress["final"] = {
                str(step): float(cost) for step, cost in zip(STEPS, costs)
            }
            atomic_json(progress_path, progress)
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for block in progress["blocks"]:
            block_index = int(block["block"])
            encode_indices = blocks[block_index]
            train_indices = (
                np.concatenate(blocks[:block_index])
                if block_index
                else np.empty(0, dtype=np.int64)
            )
            overlap = len(
                set(task_ids[train_indices]).intersection(task_ids[encode_indices])
            )
            for step in STEPS:
                cost = float(block["costs"][str(step)])
                all_blocks.append(
                    {
                        "seed": seed,
                        "step_t_index": step,
                        "block": block_index,
                        "train_examples": len(train_indices),
                        "train_base_tasks": len(set(task_ids[train_indices])),
                        "encode_examples": len(encode_indices),
                        "encode_base_tasks": len(set(task_ids[encode_indices])),
                        "train_encode_task_overlap": overlap,
                        "block_codelength_bits": cost,
                        "block_bits_per_example": cost / len(encode_indices),
                    }
                )
        for step in STEPS:
            pair_l_preq = sum(
                float(block["costs"][str(step)]) for block in progress["blocks"]
            )
            pair_l_final = float(progress["final"][str(step)])
            pair_s = pair_l_preq - pair_l_final
            base = baseline[seed]
            all_per_seed.append(
                {
                    "dataset": "arc",
                    "seed": seed,
                    "step_t_index": step,
                    "num_examples": len(labels_np),
                    "h1_L_preq_bits": base["L_preq_step1_bits"],
                    "h1_L_final_bits": base["L_final_step1_bits"],
                    "h1_S_preq_bits": base["S_preq_step1_bits"],
                    "h1_ht_L_preq_bits": pair_l_preq,
                    "h1_ht_L_final_bits": pair_l_final,
                    "h1_ht_S_preq_bits": pair_s,
                    "delta_L_preq_bits": base["L_preq_step1_bits"] - pair_l_preq,
                    "delta_L_preq_bits_per_example": (
                        base["L_preq_step1_bits"] - pair_l_preq
                    )
                    / len(labels_np),
                    "delta_S_preq_bits": base["S_preq_step1_bits"] - pair_s,
                    "delta_S_preq_bits_per_example": (
                        base["S_preq_step1_bits"] - pair_s
                    )
                    / len(labels_np),
                }
            )

    aggregate_rows = aggregate(all_per_seed)
    combined = add_predictive_information(aggregate_rows, args.predictive_csv)

    endpoint = read_csv(os.path.join(args.endpoint_dir, "aggregate_summary.csv"))[0]
    endpoint_row = combined[-1]
    differences = [
        abs(
            endpoint_row["delta_L_preq_bits_mean"]
            - float(endpoint["delta_L_preq_bits_mean"])
        ),
        abs(
            endpoint_row["delta_S_preq_bits_mean"]
            - float(endpoint["delta_S_preq_bits_mean"])
        ),
    ]
    endpoint_difference = max(differences)
    endpoint_tolerance = 0.001 * len(labels_np)
    if endpoint_difference > endpoint_tolerance:
        raise ValueError(
            f"Vectorized t=16 result differs from endpoint by {endpoint_difference} bits "
            f"(tolerance={endpoint_tolerance} bits)"
        )

    per_seed_path = os.path.join(args.output_dir, "per_seed_summary.csv")
    aggregate_path = os.path.join(args.output_dir, "aggregate_summary.csv")
    combined_path = os.path.join(args.output_dir, "combined_curve.csv")
    block_path = os.path.join(args.output_dir, "block_diagnostics.csv")
    write_csv(per_seed_path, all_per_seed)
    write_csv(aggregate_path, aggregate_rows)
    write_csv(combined_path, combined)
    write_csv(block_path, all_blocks)
    write_markdown(
        os.path.join(args.output_dir, "README.md"), combined, endpoint_difference
    )
    plot_curve(
        combined,
        "predictive_information_gain_bits_per_example_mean",
        "#d94841",
        "s",
        os.path.join(args.output_dir, "arc_conditional_predictive_information_gain.png"),
    )
    plot_curve(
        combined,
        "delta_S_preq_bits_per_example_mean",
        "#2563eb",
        "o",
        os.path.join(args.output_dir, "arc_grouped_conditional_epiplexity_gain.png"),
    )
    atomic_json(
        os.path.join(args.output_dir, "results.json"),
        {
            "protocol": "grouped_base_task_fixed20_mlp112",
            "steps": STEPS,
            "seeds": seeds,
            "per_seed": all_per_seed,
            "aggregate": combined,
            "endpoint_validation_max_abs_bits": endpoint_difference,
            "endpoint_validation_tolerance_bits": endpoint_tolerance,
        },
    )
    print(f"Saved grouped all-step results under {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
