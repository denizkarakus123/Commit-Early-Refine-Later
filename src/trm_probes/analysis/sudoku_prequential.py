import argparse
import csv
import gc
import hashlib
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.lines import Line2D

matplotlib.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
})

from trm_probes.analysis.prequential import FRACTIONS, TASKS, LegacyMLP112, set_seed
from trm_probes.analysis.prequential_order import paired_balanced_order


DEFAULT_SEEDS = [1337, 1338, 1339]
DEFAULT_STEPS = list(range(2, 16))
BASELINE_DIR = "results/prequential_mlp112_balanced_fixed20"
HELDOUT_DIR = "results/conditional_solvability_information"


class VectorizedMLP112(nn.Module):
    """Independent legacy MLP-112 probes stored along one model dimension."""

    def __init__(self, num_models, input_dim, seed):
        super().__init__()
        set_seed(seed)
        base = LegacyMLP112(input_dim=input_dim)
        first = base.layers[0]
        second = base.layers[2]
        self.weight1 = nn.Parameter(first.weight.detach().unsqueeze(0).repeat(num_models, 1, 1))
        self.bias1 = nn.Parameter(first.bias.detach().unsqueeze(0).repeat(num_models, 1))
        self.weight2 = nn.Parameter(second.weight.detach().unsqueeze(0).repeat(num_models, 1, 1))
        self.bias2 = nn.Parameter(second.bias.detach().unsqueeze(0).repeat(num_models, 1))

    def forward(self, features):
        hidden = torch.bmm(features, self.weight1.transpose(1, 2))
        hidden = F.relu(hidden + self.bias1[:, None, :])
        logits = torch.bmm(hidden, self.weight2.transpose(1, 2))
        return (logits + self.bias2[:, None, :]).squeeze(-1)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path, hash_contents=False):
    stat = os.stat(path)
    result = {
        "path": os.path.abspath(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if hash_contents:
        result["sha256"] = sha256_file(path)
    return result


def atomic_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")
    os.replace(temporary, path)


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def merge_rows(existing, new, key_fields):
    merged = {
        tuple(str(row[field]) for field in key_fields): row
        for row in existing
    }
    merged.update({
        tuple(str(row[field]) for field in key_fields): row
        for row in new
    })
    return list(merged.values())


def stable_signature(value):
    if isinstance(value, dict):
        return {
            key: stable_signature(item)
            for key, item in value.items()
            if not (key == "mtime_ns" and "sha256" in value)
        }
    if isinstance(value, list):
        return [stable_signature(item) for item in value]
    return value


def make_boundaries(num_examples):
    boundaries = [int(round(fraction * num_examples)) for fraction in FRACTIONS]
    boundaries[-1] = num_examples
    if boundaries[0] <= 0 or any(right <= left for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError(f"Invalid boundaries for N={num_examples}: {boundaries}")
    return boundaries


def load_balanced_outer_pool(npz_path, balance_seed):
    with np.load(npz_path) as data:
        labels = data["raw_accuracies"].max(axis=1).astype(np.float32)
        positive_indices = np.flatnonzero(labels == 1)
        negative_indices = np.flatnonzero(labels == 0)
        class_size = min(len(positive_indices), len(negative_indices))
        rng = np.random.default_rng(balance_seed)
        positive_indices = rng.choice(positive_indices, size=class_size, replace=False)
        negative_indices = rng.choice(negative_indices, size=class_size, replace=False)
        selected = np.concatenate([positive_indices, negative_indices])

        zl = data["raw_latents_L"]
        if zl.ndim != 3 or zl.shape[1] <= 15:
            raise ValueError(f"Expected zL outer trajectory through index 15, got {zl.shape}")
        num_steps, latent_dim = zl.shape[1:]
        outer = np.empty((len(selected), num_steps, latent_dim * 2), dtype=np.float32)
        outer[:, :, :latent_dim] = zl[selected]
        del zl
        zh = data["raw_latents_H"]
        if zh.shape != (len(labels), num_steps, latent_dim):
            raise ValueError(f"zL/zH shape mismatch: expected {(len(labels), num_steps, latent_dim)}, got {zh.shape}")
        outer[:, :, latent_dim:] = zh[selected]
        selected_labels = labels[selected]

    if int(selected_labels.sum()) * 2 != len(selected_labels):
        raise ValueError("Constructed coding pool is not exactly balanced")
    return outer, selected_labels, selected


def load_canonical_baseline(args):
    results_path = os.path.join(args.baseline_dir, "results.json")
    summary_path = os.path.join(args.baseline_dir, "per_seed_summary.csv")
    with open(results_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    checks = {
        "seeds": args.seeds,
        "balance_seed": args.balance_seed,
        "fractions": FRACTIONS,
        "epochs": 20,
        "batch_size": 256,
        "training_loss": "unweighted_bce_with_logits",
        "checkpoint_selection": "none_fixed_20_epochs",
        "L_final_evaluation": "complete_training_pool",
    }
    for key, expected in checks.items():
        if metadata.get(key) != expected:
            raise ValueError(
                f"Canonical baseline mismatch for {key}: expected {expected!r}, got {metadata.get(key)!r}"
            )
    if metadata.get("architecture") not in {"legacy_mlp112_relu", "legacy_relu"}:
        raise ValueError(f"Canonical baseline is not the legacy ReLU MLP-112: {metadata.get('architecture')}")

    with open(summary_path, "r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    baseline = {}
    for row in rows:
        if int(row["step"]) != 1:
            continue
        key = (row["task"], int(row["seed"]))
        baseline[key] = {
            "num_examples": int(row["num_examples"]),
            "L_preq_bits": float(row["L_preq_bits"]),
            "L_final_bits": float(row["L_final_bits"]),
            "S_preq_bits": float(row["S_preq_bits"]),
        }
    expected_keys = {(task, seed) for task in args.tasks for seed in args.seeds}
    missing = expected_keys - set(baseline)
    if missing:
        raise ValueError(f"Canonical h1 baseline is missing rows: {sorted(missing)}")
    return metadata, baseline, file_identity(results_path, True), file_identity(summary_path, True)


def load_heldout_results(task, args):
    path = os.path.join(args.heldout_dir, task, "conditional_information.csv")
    with open(path, "r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    result = {}
    for row in rows:
        step = int(row["step_t_index"])
        result[step] = {
            "test_examples": int(row["h1_test_total"]),
            "C1_bits_per_example": float(row["C1_bits_per_example"]),
            "C1t_bits_per_example": float(row["C1t_bits_per_example"]),
            "delta_I_bits_per_example": float(row["delta_I_bits_per_example"]),
        }
    missing = set(args.steps) - set(result)
    if missing:
        raise ValueError(f"Held-out conditional results for {task} are missing steps {sorted(missing)}")
    return result, file_identity(path, True)


def pair_batch(ordered_outer, indices, step_indices, h1_index):
    batch = ordered_outer.index_select(0, indices)
    h1 = batch[:, h1_index, :]
    ht = batch.index_select(1, step_indices).permute(1, 0, 2)
    h1 = h1.unsqueeze(0).expand(len(step_indices), -1, -1)
    return torch.cat([h1, ht], dim=-1)


def pair_slice(ordered_outer, start, end, step_indices, h1_index):
    batch = ordered_outer[start:end]
    h1 = batch[:, h1_index, :]
    ht = batch.index_select(1, step_indices).permute(1, 0, 2)
    h1 = h1.unsqueeze(0).expand(len(step_indices), -1, -1)
    return torch.cat([h1, ht], dim=-1)


def clip_per_model_grad_norm(model, max_norm):
    norm_squared = None
    for parameter in model.parameters():
        values = parameter.grad.detach().float().flatten(1).square().sum(dim=1)
        norm_squared = values if norm_squared is None else norm_squared + values
    coefficients = (max_norm / (norm_squared.sqrt() + 1e-6)).clamp(max=1.0)
    for parameter in model.parameters():
        shape = (len(coefficients),) + (1,) * (parameter.grad.ndim - 1)
        parameter.grad.mul_(coefficients.view(shape))


def train_vectorized_probes(
    ordered_outer, labels, train_end, step_indices, h1_index, args, paired_seed
):
    model = VectorizedMLP112(len(step_indices), input_dim=ordered_outer.shape[2] * 2, seed=paired_seed)
    model = model.to(ordered_outer.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    for epoch in range(1, args.epochs + 1):
        model.train()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(paired_seed + epoch)
        epoch_order = torch.randperm(train_end, generator=generator)
        for start in range(0, train_end, args.batch_size):
            indices = epoch_order[start:start + args.batch_size].to(ordered_outer.device)
            y_batch = labels.index_select(0, indices)
            logits = model(pair_batch(ordered_outer, indices, step_indices, h1_index))
            targets = y_batch.unsqueeze(0).expand_as(logits)
            per_model_loss = F.binary_cross_entropy_with_logits(
                logits, targets, reduction="none"
            ).mean(dim=1)
            optimizer.zero_grad(set_to_none=True)
            per_model_loss.sum().backward()
            clip_per_model_grad_norm(model, 1.0)
            optimizer.step()
    model.eval()
    return model


def codelength_bits(
    model, ordered_outer, labels, start, end, step_indices, h1_index, eval_batch_size
):
    totals = torch.zeros(len(step_indices), dtype=torch.float64)
    model.eval()
    with torch.no_grad():
        for batch_start in range(start, end, eval_batch_size):
            batch_end = min(batch_start + eval_batch_size, end)
            logits = model(
                pair_slice(ordered_outer, batch_start, batch_end, step_indices, h1_index)
            )
            targets = labels[batch_start:batch_end].unsqueeze(0).expand_as(logits)
            nats = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").sum(dim=1)
            totals += nats.detach().cpu().double()
    return (totals / math.log(2.0)).numpy()


def experiment_signature(
    task, npz_path, seed, pool_size, selected, args, baseline_files, heldout_file
):
    value = {
        "task": task,
        "seed": seed,
        "npz": file_identity(npz_path),
        "selected_indices_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
        "pool_size": pool_size,
        "steps": args.steps,
        "latent_timing": "post" if args.post_update else "pre",
        "fractions": FRACTIONS,
        "balance_seed": args.balance_seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "architecture": "Linear(input_dim,112) -> ReLU -> Linear(112,1)",
        "training_loss": "unweighted_bce_with_logits",
        "checkpoint_selection": "none_fixed_20_epochs",
        "L_final_evaluation": "complete_training_pool",
        "baseline_files": baseline_files,
        "heldout_file": heldout_file,
    }
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return value, hashlib.sha256(encoded).hexdigest()


def initial_progress(task, seed, boundaries, signature, signature_hash, steps):
    return {
        "task": task,
        "seed": seed,
        "steps": steps,
        "boundaries": boundaries,
        "experiment_signature": signature,
        "experiment_signature_sha256": signature_hash,
        "blocks": [{
            "block": 0,
            "train_examples": 0,
            "encode_start": 0,
            "encode_end": boundaries[0],
            "encode_examples": boundaries[0],
            "epochs": 0,
            "encoder": "uniform_0.5",
            "codelength_bits_by_step": {str(step): float(boundaries[0]) for step in steps},
        }],
        "L_final_bits_by_step": None,
    }


def run_task_seed(
    task, npz_path, outer, pool_labels, selected, seed, baseline_row, heldout_file, args, device
):
    order = paired_balanced_order(pool_labels, seed)
    ordered_outer = torch.from_numpy(outer[order]).to(device)
    labels = torch.from_numpy(pool_labels[order]).to(device)
    boundaries = make_boundaries(len(labels))
    h1_index = 0 if args.post_update else 1
    array_steps = [step - 1 if args.post_update else step for step in args.steps]
    step_indices = torch.tensor(array_steps, dtype=torch.long, device=device)
    progress_dir = os.path.join(args.output_dir, task, "progress")
    step_tag = "_".join(map(str, args.steps))
    progress_path = os.path.join(progress_dir, f"seed_{seed}_steps_{step_tag}.json")
    baseline_files = args.baseline_file_identities
    signature, signature_hash = experiment_signature(
        task, npz_path, seed, len(labels), selected, args, baseline_files, heldout_file
    )

    if os.path.exists(progress_path) and not args.force:
        with open(progress_path, "r", encoding="utf-8") as file:
            progress = json.load(file)
        if progress.get("experiment_signature_sha256") != signature_hash:
            if stable_signature(progress.get("experiment_signature")) == stable_signature(signature):
                progress["experiment_signature"] = signature
                progress["experiment_signature_sha256"] = signature_hash
                atomic_json(progress_path, progress)
            else:
                raise ValueError(
                    f"Cached progress {progress_path} does not match this experiment. "
                    "Use --force only after reviewing the changed configuration."
                )
    else:
        progress = initial_progress(task, seed, boundaries, signature, signature_hash, args.steps)
        atomic_json(progress_path, progress)

    completed_blocks = {int(row["block"]) for row in progress["blocks"]}
    print("\n" + "=" * 86)
    print(f"{task.upper()} | seed {seed} | N={len(labels)} | steps {args.steps[0]}..{args.steps[-1]}")
    print("=" * 86)
    print(f"Boundaries: {boundaries}")
    for block_index in range(1, len(boundaries)):
        if block_index in completed_blocks:
            print(f"Block {block_index}: reusing completed result")
            continue
        train_end = boundaries[block_index - 1]
        encode_end = boundaries[block_index]
        paired_seed = seed * 100 + block_index
        print(f"Block {block_index}: train=[0:{train_end}], encode=[{train_end}:{encode_end}]")
        model = train_vectorized_probes(
            ordered_outer, labels, train_end, step_indices, h1_index, args, paired_seed
        )
        costs = codelength_bits(
            model, ordered_outer, labels, train_end, encode_end, step_indices,
            h1_index, args.eval_batch_size
        )
        progress["blocks"].append({
            "block": block_index,
            "train_examples": train_end,
            "encode_start": train_end,
            "encode_end": encode_end,
            "encode_examples": encode_end - train_end,
            "epochs": args.epochs,
            "encoder": "fixed_epoch_prefix_probe",
            "codelength_bits_by_step": {
                str(step): float(cost) for step, cost in zip(args.steps, costs)
            },
        })
        progress["blocks"].sort(key=lambda row: int(row["block"]))
        atomic_json(progress_path, progress)
        print(
            f"  step {args.steps[0]}={costs[0]:.3f} bits | "
            f"step {args.steps[-1]}={costs[-1]:.3f} bits"
        )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if progress["L_final_bits_by_step"] is None:
        print("Training fixed-epoch full-pool probes for L_final...")
        full_seed = seed * 100 + len(boundaries)
        model = train_vectorized_probes(
            ordered_outer, labels, len(labels), step_indices, h1_index, args, full_seed
        )
        final_costs = codelength_bits(
            model, ordered_outer, labels, 0, len(labels), step_indices,
            h1_index, args.eval_batch_size
        )
        progress["L_final_bits_by_step"] = {
            str(step): float(cost) for step, cost in zip(args.steps, final_costs)
        }
        atomic_json(progress_path, progress)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    block_rows = []
    per_seed_rows = []
    for block in progress["blocks"]:
        for step in args.steps:
            cost = float(block["codelength_bits_by_step"][str(step)])
            block_rows.append({
                "dataset": task,
                "seed": seed,
                "step_t_index": step,
                "condition": "h1_ht",
                "block": int(block["block"]),
                "train_examples": int(block["train_examples"]),
                "encode_start": int(block["encode_start"]),
                "encode_end": int(block["encode_end"]),
                "encode_examples": int(block["encode_examples"]),
                "epochs": int(block["epochs"]),
                "block_codelength_bits": cost,
                "block_bits_per_example": cost / int(block["encode_examples"]),
                "encoder": block["encoder"],
            })

    for step in args.steps:
        pair_l_preq = sum(
            float(block["codelength_bits_by_step"][str(step)]) for block in progress["blocks"]
        )
        pair_l_final = float(progress["L_final_bits_by_step"][str(step)])
        pair_s_preq = pair_l_preq - pair_l_final
        num_examples = baseline_row["num_examples"]
        per_seed_rows.append({
            "dataset": task,
            "seed": seed,
            "step_t_index": step,
            "num_examples": num_examples,
            "h1_L_preq_bits": baseline_row["L_preq_bits"],
            "h1_L_preq_bits_per_example": baseline_row["L_preq_bits"] / num_examples,
            "h1_L_final_bits": baseline_row["L_final_bits"],
            "h1_L_final_bits_per_example": baseline_row["L_final_bits"] / num_examples,
            "h1_S_preq_bits": baseline_row["S_preq_bits"],
            "h1_S_preq_bits_per_example": baseline_row["S_preq_bits"] / num_examples,
            "h1_ht_L_preq_bits": pair_l_preq,
            "h1_ht_L_preq_bits_per_example": pair_l_preq / num_examples,
            "h1_ht_L_final_bits": pair_l_final,
            "h1_ht_L_final_bits_per_example": pair_l_final / num_examples,
            "h1_ht_S_preq_bits": pair_s_preq,
            "h1_ht_S_preq_bits_per_example": pair_s_preq / num_examples,
            "delta_L_preq_bits": baseline_row["L_preq_bits"] - pair_l_preq,
            "delta_L_preq_bits_per_example": (baseline_row["L_preq_bits"] - pair_l_preq) / num_examples,
            "delta_S_preq_bits": baseline_row["S_preq_bits"] - pair_s_preq,
            "delta_S_preq_bits_per_example": (baseline_row["S_preq_bits"] - pair_s_preq) / num_examples,
        })
    del ordered_outer, labels
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return block_rows, per_seed_rows


def mean_std(rows, key):
    values = np.array([float(row[key]) for row in rows], dtype=np.float64)
    return float(values.mean()), float(values.std(ddof=1))


def aggregate_task(task, per_seed_rows, heldout, steps):
    output = []
    for step in steps:
        rows = [row for row in per_seed_rows if row["dataset"] == task and row["step_t_index"] == step]
        if not rows:
            continue
        result = {
            "dataset": task,
            "step1_index": 1,
            "step_t_index": step,
            "num_seeds": len(rows),
            "coding_pool_examples": int(rows[0]["num_examples"]),
        }
        metrics = (
            "h1_L_preq_bits",
            "h1_L_preq_bits_per_example",
            "h1_L_final_bits",
            "h1_L_final_bits_per_example",
            "h1_S_preq_bits",
            "h1_S_preq_bits_per_example",
            "h1_ht_L_preq_bits",
            "h1_ht_L_preq_bits_per_example",
            "h1_ht_L_final_bits",
            "h1_ht_L_final_bits_per_example",
            "h1_ht_S_preq_bits",
            "h1_ht_S_preq_bits_per_example",
            "delta_L_preq_bits",
            "delta_L_preq_bits_per_example",
            "delta_S_preq_bits",
            "delta_S_preq_bits_per_example",
        )
        for metric in metrics:
            result[f"{metric}_mean"], result[f"{metric}_std"] = mean_std(rows, metric)
        result.update({
            "heldout_test_examples": heldout[step]["test_examples"],
            "heldout_C1_bits_per_example": heldout[step]["C1_bits_per_example"],
            "heldout_C1t_bits_per_example": heldout[step]["C1t_bits_per_example"],
            "heldout_delta_I_bits_per_example": heldout[step]["delta_I_bits_per_example"],
        })
        output.append(result)
    return output


def plot_task(task, rows, output_dir):
    rows = sorted(rows, key=lambda row: int(row["step_t_index"]))
    steps = np.array([int(row["step_t_index"]) for row in rows])
    plots = (
        (
            "predictive",
            np.array([float(row["heldout_delta_I_bits_per_example"]) for row in rows]),
            "Conditional predictive information gain",
            "conditional_predictive_information_gain.png",
            "#d94841",
            "s",
        ),
        (
            "epiplexity",
            np.array([float(row["delta_S_preq_bits_per_example_mean"]) for row in rows]),
            "Conditional epiplexity gain",
            "conditional_epiplexity_gain.png",
            "#2563eb",
            "o",
        ),
    )
    for plot_type, values, label, filename, color, marker in plots:
        fig, ax = plt.subplots(figsize=(2.4, 1.4), constrained_layout=True)
        ax.axhline(0.0, color="#657184", linestyle="--", linewidth=0.8)
        ax.plot(steps, values, color=color, marker=marker, linewidth=1.5, markersize=3.5)
        tick_steps = steps[::2].copy()
        tick_steps[-1] = steps[-1]
        ax.set_xticks(tick_steps)
        ax.set_xlabel("Outer step t")
        ax.set_ylabel("Gain (bits/ex.)")
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
        path = os.path.join(output_dir, task, filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=180)
        fig.savefig(os.path.splitext(path)[0] + ".pdf")
        plt.close(fig)


def plot_shared_legend(output_dir):
    handles = [
        Line2D([0], [0], color="#d94841", marker="s", linewidth=1.5, markersize=3.5),
        Line2D([0], [0], color="#2563eb", marker="o", linewidth=1.5, markersize=3.5),
    ]
    labels = ["Predictive information gain", "Epiplexity gain"]
    fig = plt.figure(figsize=(4.8, 0.3))
    fig.legend(handles, labels, loc="center", ncol=2, frameon=False)
    png_path = os.path.join(output_dir, "conditional_information_shared_legend.png")
    fig.savefig(png_path, dpi=180, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.splitext(png_path)[0] + ".pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def write_markdown(path, task_rows, args):
    with open(path, "w", encoding="utf-8") as file:
        file.write("# Conditional Prequential Epiplexity\n\n")
        file.write(
            "This experiment applies the existing balanced fixed-20-epoch MLP-112 prequential "
            "protocol to `h1 = [zL,1; zH,1]` and `[h1; ht]`. The first 2% block uses the uniform "
            "0.5 encoder. Each later block is encoded by a fresh probe trained for 20 epochs on the "
            "complete preceding prefix. `L_final` is the full-pool probe's codelength on that same pool, "
            "and `S_preq = L_preq - L_final`. There is no validation subset or checkpoint selection.\n\n"
        )
        file.write(
            f"Seeds: {', '.join(map(str, args.seeds))}; balance seed: {args.balance_seed}; "
            f"fractions: {', '.join(f'{value:.0%}' for value in FRACTIONS)}; batch size: {args.batch_size}; "
            f"AdamW (`lr={args.lr:g}`, `weight_decay={args.weight_decay:g}`). Training and coding use "
            "unweighted BCE on raw logits. Conditional gains are paired by seed. Conditional predictive "
            "information gain is imported from the separate held-out conditional solvability experiment.\n\n"
        )
        file.write("| Dataset | Step | Delta L_preq (bits/ex) | Delta S_preq (bits/ex) | Conditional predictive information gain (bits/ex) |\n")
        file.write("| --- | ---: | ---: | ---: | ---: |\n")
        for row in task_rows:
            delta_l_mean = float(row["delta_L_preq_bits_per_example_mean"])
            delta_l_std = float(row["delta_L_preq_bits_per_example_std"])
            delta_s_mean = float(row["delta_S_preq_bits_per_example_mean"])
            delta_s_std = float(row["delta_S_preq_bits_per_example_std"])
            heldout_delta = float(row["heldout_delta_I_bits_per_example"])
            file.write(
                f"| {row['dataset']} | {row['step_t_index']} | "
                f"{delta_l_mean:.6f} +/- {delta_l_std:.6f} | "
                f"{delta_s_mean:.6f} +/- {delta_s_std:.6f} | "
                f"{heldout_delta:.6f} |\n"
            )


def self_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(17)
    features = torch.randn(2, 9, 12, device=device)
    labels = torch.randint(0, 2, (9,), device=device).float()
    vectorized = VectorizedMLP112(2, 12, seed=91).to(device)
    references = []
    for _ in range(2):
        set_seed(91)
        references.append(LegacyMLP112(input_dim=12).to(device))
    with torch.no_grad():
        actual = vectorized(features)
        expected = torch.stack([model(features[index]) for index, model in enumerate(references)])
    if not torch.allclose(actual, expected, atol=1e-6, rtol=1e-6):
        raise AssertionError("Vectorized MLP forward pass differs from independent LegacyMLP112 probes")

    vector_optimizer = torch.optim.AdamW(vectorized.parameters(), lr=1e-4, weight_decay=1e-2)
    reference_optimizers = [
        torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
        for model in references
    ]
    logits = vectorized(features)
    vector_loss = F.binary_cross_entropy_with_logits(
        logits, labels.unsqueeze(0).expand_as(logits), reduction="none"
    ).mean(dim=1).sum()
    vector_optimizer.zero_grad(set_to_none=True)
    vector_loss.backward()
    clip_per_model_grad_norm(vectorized, 1.0)
    vector_optimizer.step()
    for index, (model, optimizer) in enumerate(zip(references, reference_optimizers)):
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(features[index]), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    reference_parameters = (
        torch.stack([model.layers[0].weight for model in references]),
        torch.stack([model.layers[0].bias for model in references]),
        torch.stack([model.layers[2].weight for model in references]),
        torch.stack([model.layers[2].bias for model in references]),
    )
    for actual_parameter, expected_parameter in zip(vectorized.parameters(), reference_parameters):
        if not torch.allclose(actual_parameter, expected_parameter, atol=2e-6, rtol=2e-6):
            raise AssertionError("Vectorized optimizer update differs from independent probe updates")
    print("Self-test passed: vectorized probes match independent MLP-112 forward and optimizer steps.")


def main():
    parser = argparse.ArgumentParser(
        description="Conditional fixed-epoch prequential epiplexity for ARC and Sudoku MLP-112 probes."
    )
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=sorted(TASKS))
    parser.add_argument("--steps", nargs="+", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--balance-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--baseline-dir", default=BASELINE_DIR)
    parser.add_argument("--heldout-dir", default=HELDOUT_DIR)
    parser.add_argument("--output-dir", default="runs/conditional_prequential_epiplexity")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--post-update",
        action="store_true",
        help="Use *_post.npz files, where array index 0 is semantic outer step 1.",
    )
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Merge newly computed timesteps into the existing canonical result tables.",
    )
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.epochs != 20 or args.batch_size != 256:
        parser.error("The canonical epiplexity protocol requires --epochs 20 and --batch-size 256")
    if not math.isclose(args.lr, 1e-4) or not math.isclose(args.weight_decay, 1e-2):
        parser.error("The canonical epiplexity protocol requires --lr 1e-4 and --weight-decay 1e-2")
    max_step = 16 if args.post_update else 15
    if args.steps != sorted(set(args.steps)) or any(step < 2 or step > max_step for step in args.steps):
        parser.error(f"--steps must be unique, sorted semantic outer steps in [2, {max_step}]")
    if args.seeds != DEFAULT_SEEDS:
        parser.error(f"The canonical paired seeds are {DEFAULT_SEEDS}")

    baseline_metadata, baseline, baseline_results_id, baseline_summary_id = load_canonical_baseline(args)
    args.baseline_file_identities = {
        "results_json": baseline_results_id,
        "per_seed_summary_csv": baseline_summary_id,
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("Protocol: legacy MLP-112, fixed 20 epochs, unweighted BCE, no validation selection")
    all_blocks = []
    all_per_seed = []
    all_aggregate = []
    heldout_identities = {}
    pool_metadata = {}

    for task in args.tasks:
        heldout, heldout_identity = load_heldout_results(task, args)
        heldout_identities[task] = heldout_identity
        print(f"Loading balanced {task} outer trajectories...")
        npz_path = (
            os.path.splitext(TASKS[task])[0] + "_post.npz"
            if args.post_update
            else TASKS[task]
        )
        with np.load(npz_path) as timing_data:
            timing = str(timing_data["latent_timing"]) if "latent_timing" in timing_data else "pre"
        expected_timing = "post" if args.post_update else "pre"
        if timing != expected_timing:
            raise ValueError(f"Expected {expected_timing!r} timing in {npz_path}, found {timing!r}")
        outer, pool_labels, selected = load_balanced_outer_pool(npz_path, args.balance_seed)
        expected_pool_size = int(baseline_metadata["pool_sizes"][task])
        if len(pool_labels) != expected_pool_size:
            raise ValueError(
                f"Balanced {task} pool has {len(pool_labels)} examples; canonical result has {expected_pool_size}"
            )
        pool_metadata[task] = {
            "examples": len(pool_labels),
            "positives": int(pool_labels.sum()),
            "negatives": int(len(pool_labels) - pool_labels.sum()),
            "selected_indices_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
        }
        print(
            f"Balanced {task} pool: {len(pool_labels)} examples "
            f"({int(pool_labels.sum())}/{int(len(pool_labels) - pool_labels.sum())})"
        )
        for seed in args.seeds:
            block_rows, seed_rows = run_task_seed(
                task,
                npz_path,
                outer,
                pool_labels,
                selected,
                seed,
                baseline[(task, seed)],
                heldout_identity,
                args,
                device,
            )
            all_blocks.extend(block_rows)
            all_per_seed.extend(seed_rows)
            write_csv(os.path.join(args.output_dir, "blockwise_losses.partial.csv"), all_blocks)
            write_csv(os.path.join(args.output_dir, "per_seed_summary.partial.csv"), all_per_seed)
        task_aggregate = aggregate_task(task, all_per_seed, heldout, args.steps)
        task_csv = os.path.join(
            args.output_dir, task, "conditional_prequential_epiplexity.csv"
        )
        if args.merge_existing:
            task_aggregate = merge_rows(
                read_csv(task_csv), task_aggregate, ("dataset", "step_t_index")
            )
            task_aggregate.sort(key=lambda row: int(row["step_t_index"]))
        all_aggregate.extend(task_aggregate)
        task_dir = os.path.join(args.output_dir, task)
        write_csv(task_csv, task_aggregate)
        plot_task(task, task_aggregate, args.output_dir)
        del outer, pool_labels, selected
        gc.collect()

    plot_shared_legend(args.output_dir)
    blocks_path = os.path.join(args.output_dir, "blockwise_losses.csv")
    per_seed_path = os.path.join(args.output_dir, "per_seed_summary.csv")
    if args.merge_existing:
        all_blocks = merge_rows(
            read_csv(blocks_path), all_blocks,
            ("dataset", "seed", "step_t_index", "condition", "block"),
        )
        all_per_seed = merge_rows(
            read_csv(per_seed_path), all_per_seed,
            ("dataset", "seed", "step_t_index"),
        )
    write_csv(blocks_path, all_blocks)
    write_csv(per_seed_path, all_per_seed)
    write_csv(os.path.join(args.output_dir, "conditional_prequential_epiplexity_all.csv"), all_aggregate)
    results = {
        "protocol_source": os.path.abspath(args.baseline_dir),
        "representation_h1": "[zL,1; zH,1]",
        "representation_pair": "[zL,1; zH,1; zL,t; zH,t]",
        "interpretation": "probe-accessible conditional prequential gains using the existing S_preq estimator",
        "seeds": args.seeds,
        "balance_seed": args.balance_seed,
        "computed_steps": args.steps,
        "steps": sorted({int(row["step_t_index"]) for row in all_aggregate}),
        "fractions": FRACTIONS,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "architecture": "Linear(input_dim,112) -> ReLU -> Linear(112,1)",
        "training_loss": "unweighted_bce_with_logits",
        "checkpoint_selection": "none_fixed_20_epochs",
        "L_final_evaluation": "complete_training_pool",
        "S_preq_definition": "L_preq - L_final",
        "baseline_files": args.baseline_file_identities,
        "heldout_files": heldout_identities,
        "pool_metadata": pool_metadata,
        "per_seed": all_per_seed,
        "aggregate": all_aggregate,
    }
    atomic_json(os.path.join(args.output_dir, "results.json"), results)
    write_markdown(
        os.path.join(args.output_dir, "CONDITIONAL_PREQUENTIAL_EPIPLEXITY.md"),
        all_aggregate,
        args,
    )
    print(f"Saved results under {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
