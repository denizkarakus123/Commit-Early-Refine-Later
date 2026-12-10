"""Three-seed tables for conditional predictive information and epiplexity."""

import argparse
import csv
import gc
import json
import math
import os
from dataclasses import replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from trm_probes.analysis.conditional_protocol import (
    TASKS,
    ConditionalMLP112,
    load_task_ids,
    post_update_config,
    set_seed,
    split_digest,
)
from trm_probes.analysis.sudoku_prequential import VectorizedMLP112, clip_per_model_grad_norm


DEFAULT_SEEDS = [1337, 1338, 1339]
DEFAULT_STEPS = list(range(2, 17))
EPI_PER_SEED = "results/conditional_prequential_epiplexity/per_seed_summary.csv"


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def batch_states(zl, zh, indices, device):
    if isinstance(zl, torch.Tensor):
        index_tensor = torch.as_tensor(indices, dtype=torch.long, device=zl.device)
        return torch.cat([
            zl.index_select(0, index_tensor), zh.index_select(0, index_tensor)
        ], dim=2).to(device)
    zl_batch = torch.from_numpy(np.ascontiguousarray(zl[indices])).to(
        device, non_blocking=True
    )
    zh_batch = torch.from_numpy(np.ascontiguousarray(zh[indices])).to(
        device, non_blocking=True
    )
    return torch.cat([zl_batch, zh_batch], dim=2)


def pair_features(states, step_indices):
    h1 = states[:, 0, :]
    ht = states.index_select(1, step_indices).permute(1, 0, 2)
    expanded_h1 = h1.unsqueeze(0).expand(len(step_indices), -1, -1)
    return h1, torch.cat([expanded_h1, ht], dim=2)


def infer_models(
    baseline, pairs, zl, zh, labels, indices, step_indices, batch_size, device
):
    baseline_logits = []
    pair_logits = []
    baseline.eval()
    pairs.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]
            states = batch_states(zl, zh, batch_indices, device)
            h1, paired = pair_features(states, step_indices)
            baseline_logits.append(baseline(h1).float().cpu())
            pair_logits.append(pairs(paired).float().cpu())
    return (
        torch.cat(baseline_logits).numpy().astype(np.float64),
        torch.cat(pair_logits, dim=1).numpy().astype(np.float64),
        labels[indices].astype(np.int64),
    )


def weighted_losses(logits, targets, pos_weight):
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    weights = torch.where(targets > 0.5, pos_weight, 1.0)
    return (losses * weights).mean(dim=1)


def index_loader(indices, batch_size, shuffle, device):
    return DataLoader(
        TensorDataset(torch.from_numpy(np.asarray(indices, dtype=np.int64))),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


def infer_baseline(model, zl, zh, labels, indices, batch_size, device):
    logits = []
    model.eval()
    with torch.no_grad():
        for (batch_indices,) in index_loader(indices, batch_size, False, device):
            batch_indices = batch_indices.numpy()
            states = batch_states(zl, zh, batch_indices, device)
            logits.append(model(states[:, 0, :]).float().cpu())
    return torch.cat(logits).numpy().astype(np.float64), labels[indices].astype(np.int64)


def infer_pairs(model, zl, zh, labels, indices, step_indices, batch_size, device):
    logits = []
    model.eval()
    with torch.no_grad():
        for (batch_indices,) in index_loader(indices, batch_size, False, device):
            batch_indices = batch_indices.numpy()
            states = batch_states(zl, zh, batch_indices, device)
            _, paired = pair_features(states, step_indices)
            logits.append(model(paired).float().cpu())
    return (
        torch.cat(logits, dim=1).numpy().astype(np.float64),
        labels[indices].astype(np.int64),
    )


def selected_state(model, selection_mask, stored_state):
    current = model.state_dict()
    for name, value in current.items():
        cpu_value = value.detach().float().cpu()
        if stored_state[name] is None:
            stored_state[name] = cpu_value.clone()
        elif selection_mask is None:
            stored_state[name].copy_(cpu_value)
        else:
            stored_state[name][selection_mask] = cpu_value[selection_mask]


def train_seed(
    task,
    seed,
    zl,
    zh,
    labels,
    train_idx,
    val_idx,
    test_zl,
    test_zh,
    test_labels,
    steps,
    args,
    device,
):
    step_indices = torch.tensor([step - 1 for step in steps], device=device)
    latent_dim = zl.shape[2] + zh.shape[2]
    positives = int(labels[train_idx].sum())
    negatives = len(train_idx) - positives
    pos_weight = torch.tensor(
        negatives / max(positives, 1), dtype=torch.float32, device=device
    )

    # Train the h1 baseline independently so its RNG stream exactly follows the
    # original model-initialization -> DataLoader(shuffle=True) sequence.
    set_seed(seed)
    baseline = ConditionalMLP112(latent_dim).to(device)
    baseline_optimizer = torch.optim.AdamW(
        baseline.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    baseline_loader = index_loader(train_idx, args.batch_size, True, device)
    best_baseline_acc = -1.0
    baseline_state = {name: None for name in baseline.state_dict()}
    baseline_best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        baseline.train()
        for (batch_indices,) in baseline_loader:
            batch_indices = batch_indices.numpy()
            states = batch_states(zl, zh, batch_indices, device)
            h1 = states[:, 0, :]
            targets = torch.from_numpy(labels[batch_indices].astype(np.float32)).to(
                device, non_blocking=True
            )
            baseline_optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                baseline_logits = baseline(h1)
                baseline_loss = F.binary_cross_entropy_with_logits(
                    baseline_logits, targets, pos_weight=pos_weight
                )
            baseline_loss.backward()
            torch.nn.utils.clip_grad_norm_(baseline.parameters(), 1.0)
            baseline_optimizer.step()
        val_baseline, val_labels = infer_baseline(
            baseline, zl, zh, labels, val_idx, args.eval_batch_size, device
        )
        baseline_acc = accuracy_score(val_labels, val_baseline >= 0.0)
        if baseline_acc > best_baseline_acc:
            best_baseline_acc = baseline_acc
            baseline_best_epoch = epoch
            selected_state(baseline, None, baseline_state)
        print(
            f"  {task} seed {seed} baseline epoch {epoch:02d}/{args.epochs} | "
            f"val acc={baseline_acc:.4f}",
            flush=True,
        )
    baseline.load_state_dict(baseline_state)

    # Every vectorized slice is an independent MLP with the exact RNG state,
    # minibatch order, loss, clipping, and AdamW update of a standalone pair probe.
    pairs = VectorizedMLP112(len(steps), latent_dim * 2, seed=seed).to(device)
    pair_optimizer = torch.optim.AdamW(
        pairs.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    pair_loader = index_loader(train_idx, args.batch_size, True, device)
    best_pair_acc = np.full(len(steps), -1.0)
    pair_state = {name: None for name in pairs.state_dict()}
    pair_best_epochs = np.zeros(len(steps), dtype=np.int64)
    for epoch in range(1, args.epochs + 1):
        pairs.train()
        for (batch_indices,) in pair_loader:
            batch_indices = batch_indices.numpy()
            states = batch_states(zl, zh, batch_indices, device)
            _, paired = pair_features(states, step_indices)
            targets = torch.from_numpy(labels[batch_indices].astype(np.float32)).to(
                device, non_blocking=True
            )
            pair_optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                pair_logits = pairs(paired)
                pair_targets = targets.unsqueeze(0).expand_as(pair_logits)
                pair_losses = weighted_losses(pair_logits, pair_targets, pos_weight)
            pair_losses.sum().backward()
            clip_per_model_grad_norm(pairs, 1.0)
            pair_optimizer.step()
        val_pairs, val_labels = infer_pairs(
            pairs, zl, zh, labels, val_idx, step_indices, args.eval_batch_size, device
        )
        pair_acc = np.array(
            [accuracy_score(val_labels, logits >= 0.0) for logits in val_pairs]
        )
        improved = pair_acc > best_pair_acc
        if improved.any():
            best_pair_acc[improved] = pair_acc[improved]
            pair_best_epochs[improved] = epoch
            selected_state(pairs, improved, pair_state)
        print(
            f"  {task} seed {seed} pairs epoch {epoch:02d}/{args.epochs} | "
            f"val mean={pair_acc.mean():.4f}, min={pair_acc.min():.4f}, "
            f"max={pair_acc.max():.4f}",
            flush=True,
        )
    pairs.load_state_dict(pair_state)
    test_indices = np.arange(len(test_labels), dtype=np.int64)
    baseline_logits, baseline_test_labels = infer_baseline(
        baseline,
        test_zl,
        test_zh,
        test_labels,
        test_indices,
        args.eval_batch_size,
        device,
    )
    pair_logits, pair_test_labels = infer_pairs(
        pairs,
        test_zl,
        test_zh,
        test_labels,
        test_indices,
        step_indices,
        args.eval_batch_size,
        device,
    )
    if not np.array_equal(baseline_test_labels, pair_test_labels):
        raise AssertionError("Baseline and pair test labels differ")
    test_labels = baseline_test_labels
    baseline_bits = (
        np.logaddexp(0.0, baseline_logits) - test_labels * baseline_logits
    ).sum() / math.log(2.0)
    rows = []
    for model_index, step in enumerate(steps):
        logits = pair_logits[model_index]
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))
        pair_bits = (
            np.logaddexp(0.0, logits) - test_labels * logits
        ).sum() / math.log(2.0)
        rows.append({
            "dataset": task,
            "seed": seed,
            "step_t_index": step,
            "test_examples": len(test_labels),
            "C1_bits_per_example": baseline_bits / len(test_labels),
            "C1t_bits_per_example": pair_bits / len(test_labels),
            "delta_I_bits_per_example": (baseline_bits - pair_bits) / len(test_labels),
            "h1_ht_auroc": roc_auc_score(test_labels, probabilities),
            "h1_ht_auprc": average_precision_score(test_labels, probabilities),
            "h1_ht_accuracy_at_0_5": accuracy_score(test_labels, probabilities >= 0.5),
            "h1_best_validation_accuracy": best_baseline_acc,
            "h1_best_epoch": baseline_best_epoch,
            "h1_ht_best_validation_accuracy": best_pair_acc[model_index],
            "h1_ht_best_epoch": int(pair_best_epochs[model_index]),
        })
    del baseline, pairs
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def mean_std(rows, key):
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    return values.mean(), values.std(ddof=1)


def aggregate_predictive(per_seed_rows):
    output = []
    datasets = sorted({row["dataset"] for row in per_seed_rows})
    for task in datasets:
        task_steps = sorted(
            {int(row["step_t_index"]) for row in per_seed_rows if row["dataset"] == task}
        )
        for step in task_steps:
            rows = [
                row for row in per_seed_rows
                if row["dataset"] == task and int(row["step_t_index"]) == step
            ]
            result = {
                "dataset": task,
                "step_t_index": step,
                "num_seeds": len(rows),
                "test_examples": int(rows[0]["test_examples"]),
            }
            for key in (
                "C1_bits_per_example",
                "C1t_bits_per_example",
                "delta_I_bits_per_example",
            ):
                result[f"{key}_mean"], result[f"{key}_std"] = mean_std(rows, key)
            output.append(result)
    return output


def aggregate_epiplexity(path):
    rows = read_csv(path)
    output = []
    for task in sorted({row["dataset"] for row in rows}):
        for step in sorted(
            {int(row["step_t_index"]) for row in rows if row["dataset"] == task}
        ):
            selected = [
                row for row in rows
                if row["dataset"] == task and int(row["step_t_index"]) == step
            ]
            delta_mean, delta_std = mean_std(
                selected, "delta_S_preq_bits_per_example"
            )
            h1_mean, h1_std = mean_std(selected, "h1_S_preq_bits_per_example")
            pair_mean, pair_std = mean_std(
                selected, "h1_ht_S_preq_bits_per_example"
            )
            output.append({
                "dataset": task,
                "step_t_index": step,
                "num_seeds": len(selected),
                "S_preq_h1_bits_per_example_mean": h1_mean,
                "S_preq_h1_bits_per_example_std": h1_std,
                "S_preq_h1_ht_bits_per_example_mean": pair_mean,
                "S_preq_h1_ht_bits_per_example_std": pair_std,
                "conditional_epiplexity_gain_bits_per_example_mean": delta_mean,
                "conditional_epiplexity_gain_bits_per_example_std": delta_std,
            })
    return output


def write_markdown(path, predictive, epiplexity):
    with open(path, "w", encoding="utf-8") as file:
        file.write("# Conditional Gain Tables (Three Seeds)\n\n")
        file.write(
            "Values are mean +/- sample standard deviation over paired model seeds "
            "1337, 1338, and 1339. Predictive information is held-out "
            "`C1 - C1,t`; the epiplexity proxy is `S_preq(h1) - S_preq(h1,ht)`.\n\n"
        )
        for task in ("arc", "sudoku"):
            file.write(f"## {task.upper()}\n\n")
            file.write("| Step | Predictive information gain (bits/ex.) | Epiplexity gain (bits/ex.) |\n")
            file.write("| ---: | ---: | ---: |\n")
            pred = {int(row["step_t_index"]): row for row in predictive if row["dataset"] == task}
            epi = {int(row["step_t_index"]): row for row in epiplexity if row["dataset"] == task}
            for step in sorted(set(pred).intersection(epi)):
                p_row = pred[step]
                e_row = epi[step]
                file.write(
                    f"| {step} | {p_row['delta_I_bits_per_example_mean']:.6f} +/- "
                    f"{p_row['delta_I_bits_per_example_std']:.6f} | "
                    f"{e_row['conditional_epiplexity_gain_bits_per_example_mean']:.6f} +/- "
                    f"{e_row['conditional_epiplexity_gain_bits_per_example_std']:.6f} |\n"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=sorted(TASKS))
    parser.add_argument("--steps", nargs="+", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--split-seed", type=int, default=1337)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--epiplexity-per-seed", default=EPI_PER_SEED)
    parser.add_argument("--output-dir", default="runs/conditional_gain_tables_3seed")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.steps != sorted(set(args.steps)) or any(step < 2 or step > 16 for step in args.steps):
        parser.error("--steps must be unique sorted semantic steps in [2, 16]")
    if len(args.seeds) < 2:
        parser.error("At least two seeds are required to report a sample standard deviation")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    per_seed_path = os.path.join(args.output_dir, "predictive_information_per_seed.csv")
    cached = read_csv(per_seed_path) if os.path.exists(per_seed_path) and not args.force else []
    per_seed = {
        (row["dataset"], int(row["seed"]), int(row["step_t_index"])): row
        for row in cached
    }
    split_metadata = {}
    print(f"Device: {device}; fixed split seed: {args.split_seed}; model seeds: {args.seeds}")

    for task in args.tasks:
        config = post_update_config(TASKS[task])
        with np.load(config.train_npz) as train_data:
            zl_train = train_data["raw_latents_L"].astype(np.float32)
            zh_train = train_data["raw_latents_H"].astype(np.float32)
            y_train = train_data["raw_accuracies"].max(axis=1).astype(np.int64)
        with np.load(config.test_npz) as test_data:
            zl_test = test_data["raw_latents_L"].astype(np.float32)
            zh_test = test_data["raw_latents_H"].astype(np.float32)
            y_test = test_data["raw_accuracies"].max(axis=1).astype(np.int64)
        if int(y_test.sum()) * 2 != len(y_test):
            raise ValueError(f"{task} test set is not balanced")
        groups = load_task_ids(config.train_dir, len(y_train))
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=0.1, random_state=args.split_seed
        )
        train_idx, val_idx = next(splitter.split(zl_train, y_train, groups=groups))
        split_metadata[task] = {
            "train_examples": len(train_idx),
            "validation_examples": len(val_idx),
            "test_examples": len(y_test),
            "split_sha256": split_digest(train_idx, val_idx),
        }
        for seed in args.seeds:
            keys = [(task, seed, step) for step in args.steps]
            if all(key in per_seed for key in keys) and not args.force:
                print(f"Reusing {task} seed {seed}")
                continue
            print(f"\nTraining {task} paired held-out probes for seed {seed}", flush=True)
            rows = train_seed(
                task,
                seed,
                zl_train,
                zh_train,
                y_train,
                train_idx,
                val_idx,
                zl_test,
                zh_test,
                y_test,
                args.steps,
                args,
                device,
            )
            for row in rows:
                per_seed[(task, seed, int(row["step_t_index"]))] = row
            ordered = sorted(per_seed.values(), key=lambda row: (row["dataset"], int(row["seed"]), int(row["step_t_index"])))
            write_csv(per_seed_path, ordered)
        del zl_train, zh_train, zl_test, zh_test
        gc.collect()

    per_seed_rows = sorted(
        per_seed.values(), key=lambda row: (row["dataset"], int(row["seed"]), int(row["step_t_index"]))
    )
    predictive = aggregate_predictive(per_seed_rows)
    epiplexity = aggregate_epiplexity(args.epiplexity_per_seed)
    predictive_path = os.path.join(
        args.output_dir, "conditional_predictive_information_gain.csv"
    )
    epiplexity_path = os.path.join(
        args.output_dir, "conditional_epiplexity_gain.csv"
    )
    markdown_path = os.path.join(args.output_dir, "CONDITIONAL_GAIN_TABLES.md")
    write_csv(predictive_path, predictive)
    write_csv(epiplexity_path, epiplexity)
    write_markdown(markdown_path, predictive, epiplexity)
    with open(os.path.join(args.output_dir, "metadata.json"), "w", encoding="utf-8") as file:
        json.dump({
            "model_seeds": args.seeds,
            "split_seed": args.split_seed,
            "steps": args.steps,
            "architecture": "Linear(input_dim,112) -> ReLU -> Linear(112,1)",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "optimizer": "AdamW",
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "training_loss": "weighted BCEWithLogitsLoss",
            "checkpoint_selection": "highest validation accuracy at threshold 0.5",
            "test_codelength": "summed unweighted BCEWithLogitsLoss / ln(2)",
            "split_metadata": split_metadata,
            "plots_changed": False,
        }, file, indent=2)
        file.write("\n")
    print(f"Saved {predictive_path}")
    print(f"Saved {epiplexity_path}")
    print(f"Saved {markdown_path}")


if __name__ == "__main__":
    main()
