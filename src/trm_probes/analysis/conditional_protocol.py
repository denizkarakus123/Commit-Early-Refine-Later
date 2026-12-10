"""Held-out probe-accessible information in h_t conditional on h_1."""

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from trm_probes.probes.evaluate import select_thresholds, threshold_metrics
from trm_probes.data.groups import load_task_ids
from trm_probes.probes.train import load_state_dict


@dataclass(frozen=True)
class TaskConfig:
    train_dir: str
    test_dir: str
    train_npz: str
    test_npz: str
    step1_checkpoint: str
    step1_metrics: str
    logistic_step1_checkpoint: str
    logistic_step1_metrics: str


TASKS = {
    "arc": TaskConfig(
        train_dir="data/arc1concept-aug-1000/probe_train_subset_128",
        test_dir="data/arc1concept-aug-1000/probe_test_subset_128",
        train_npz="data/arc1concept-aug-1000/probe_train_latents.npz",
        test_npz="data/arc1concept-aug-1000/probe_test_balanced_latents.npz",
        step1_checkpoint="checkpoints/arc/probes_relu_no_norm/best_mlp_step1_112_acc.pt",
        step1_metrics="results/arc/probes/metrics_relu_no_norm/mlp_step1_112.json",
        logistic_step1_checkpoint="checkpoints/arc/probes_relu_no_norm/best_logistic_step1_acc.pt",
        logistic_step1_metrics="results/arc/probes/metrics_relu_no_norm/logistic_step1.json",
    ),
    "sudoku": TaskConfig(
        train_dir="data/sudoku-extreme-1k-aug-1000/probe_train_from_test_20000",
        test_dir="data/sudoku-extreme-1k-aug-1000/probe_test_from_test_20000",
        train_npz="data/sudoku-extreme-1k-aug-1000/probe_train_latents.npz",
        test_npz="data/sudoku-extreme-1k-aug-1000/probe_test_balanced_latents.npz",
        step1_checkpoint="checkpoints/sudoku/probes_relu_no_norm/best_mlp_step1_112_acc.pt",
        step1_metrics="results/sudoku/probes/metrics_relu_no_norm/mlp_step1_112.json",
        logistic_step1_checkpoint="checkpoints/sudoku/probes_relu_no_norm/best_logistic_step1_acc.pt",
        logistic_step1_metrics="results/sudoku/probes/metrics_relu_no_norm/logistic_step1.json",
    ),
}


class ConditionalMLP112(nn.Module):
    """The existing legacy MLP-112 probe with a configurable input width."""

    def __init__(self, input_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 112),
            nn.ReLU(),
            nn.Linear(112, 1),
        )

    def forward(self, features):
        return self.mlp(features).squeeze(-1)


class ConditionalLogistic(nn.Module):
    """The existing linear logistic probe with a configurable input width."""

    def __init__(self, input_dim):
        super().__init__()
        self.head = nn.Linear(input_dim, 1)

    def forward(self, features):
        return self.head(features).squeeze(-1)


def build_probe(probe_type, input_dim):
    if probe_type == "logistic":
        return ConditionalLogistic(input_dim)
    return ConditionalMLP112(input_dim)


def architecture_description(probe_type):
    if probe_type == "logistic":
        return "Linear(input_dim,1)"
    return "Linear(input_dim,112) -> ReLU -> Linear(112,1)"


def baseline_paths(config, probe_type):
    if probe_type == "logistic":
        return config.logistic_step1_checkpoint, config.logistic_step1_metrics
    return config.step1_checkpoint, config.step1_metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path, hash_contents=False):
    stat = os.stat(path)
    identity = {
        "path": os.path.abspath(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if hash_contents:
        identity["sha256"] = sha256_file(path)
    return identity


def split_digest(train_idx, val_idx):
    digest = hashlib.sha256()
    digest.update(np.asarray(train_idx, dtype=np.int64).tobytes())
    digest.update(np.asarray(val_idx, dtype=np.int64).tobytes())
    return digest.hexdigest()


def experiment_signature(task, config, step, train_idx, val_idx, args):
    baseline_checkpoint, _ = baseline_paths(config, args.probe_type)
    signature = {
        "dataset": task,
        "step1_index": 1,
        "step_t_index": step,
        "probe_type": args.probe_type,
        "architecture": architecture_description(args.probe_type),
        "train_npz": file_identity(config.train_npz),
        "test_npz": file_identity(config.test_npz),
        "baseline_checkpoint": file_identity(baseline_checkpoint, hash_contents=True),
        "split_sha256": split_digest(train_idx, val_idx),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "seed": args.seed,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "training_loss": "weighted BCEWithLogitsLoss",
        "checkpoint_selection": "validation_accuracy_at_0_5",
        "heldout_loss": "unweighted BCEWithLogitsLoss / ln(2)",
    }
    encoded = json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
    return signature, hashlib.sha256(encoded).hexdigest()


def verify_source_split(config):
    train_count = int(
        np.load(os.path.join(config.train_dir, "all__puzzle_indices.npy"))[-1]
    )
    test_count = int(
        np.load(os.path.join(config.test_dir, "all__puzzle_indices.npy"))[-1]
    )
    identifiers_path = os.path.join(os.path.dirname(config.train_dir), "identifiers.json")
    with open(identifiers_path, "r", encoding="utf-8") as file:
        identifiers = json.load(file)
    if len(identifiers) > 1:
        def global_groups(data_dir, count):
            puzzle_indices = np.load(os.path.join(data_dir, "all__puzzle_indices.npy"))
            sample_to_puzzle = np.searchsorted(
                puzzle_indices, np.arange(count), side="right"
            ) - 1
            puzzle_ids = np.load(
                os.path.join(data_dir, "all__puzzle_identifiers.npy")
            )
            return {
                identifiers[int(puzzle_ids[index])].split("|||")[0]
                for index in sample_to_puzzle
            }

        train_groups = global_groups(config.train_dir, train_count)
        test_groups = global_groups(config.test_dir, test_count)
        overlap = train_groups.intersection(test_groups)
        mode = "global_base_task_identifier"
    else:
        def exact_examples(data_dir):
            inputs = np.load(os.path.join(data_dir, "all__inputs.npy"), mmap_mode="r")
            labels = np.load(os.path.join(data_dir, "all__labels.npy"), mmap_mode="r")
            return {
                hashlib.sha256(input_row.tobytes() + label_row.tobytes()).digest()
                for input_row, label_row in zip(inputs, labels)
            }

        train_groups = exact_examples(config.train_dir)
        test_groups = exact_examples(config.test_dir)
        overlap = train_groups.intersection(test_groups)
        mode = "exact_input_label_fingerprint"
    if overlap:
        raise ValueError(
            f"Physical train/test source directories overlap under {mode}: {len(overlap)}"
        )
    return {
        "verification_mode": mode,
        "train_source_examples": train_count,
        "test_source_examples": test_count,
        "train_task_groups": len(train_groups),
        "test_task_groups": len(test_groups),
        "overlapping_task_groups": 0,
    }


def verify_baseline_provenance(config, baseline_metrics, probe_type):
    _, baseline_metrics_path = baseline_paths(config, probe_type)
    with open(baseline_metrics_path, "r", encoding="utf-8") as file:
        recorded = json.load(file)
    expected = {
        "model_type": probe_type,
        "feature_source": "both",
        "step_only": 1,
    }
    if probe_type == "mlp":
        expected["mlp_hidden_dims"] = "112"
    for key, value in expected.items():
        if recorded.get(key) != value:
            raise ValueError(
                f"Baseline metrics {baseline_metrics_path} has {key}={recorded.get(key)!r}, "
                f"expected {value!r}"
            )
    comparisons = {
        "validation_auprc": "validation_auprc",
        "validation_auroc": "validation_auroc",
        "validation_accuracy_at_0_5": "validation_accuracy_at_0_5",
        "auprc": "auprc",
        "auroc": "auroc",
        "accuracy_at_0_5": "accuracy_at_0_5",
    }
    for current_key, recorded_key in comparisons.items():
        if not math.isclose(
            baseline_metrics[current_key], recorded[recorded_key], rel_tol=1e-5, abs_tol=1e-6
        ):
            raise ValueError(
                f"Recomputed baseline {current_key}={baseline_metrics[current_key]} does not "
                f"match {baseline_metrics_path} ({recorded[recorded_key]})"
            )
    return file_identity(baseline_metrics_path, hash_contents=True)


def make_features(zl, zh, indices, step1_index, step_t_index=None):
    h1 = np.concatenate(
        [zl[indices, step1_index, :], zh[indices, step1_index, :]],
        axis=1,
    )
    if step_t_index is None:
        return np.ascontiguousarray(h1, dtype=np.float32)
    ht = np.concatenate(
        [zl[indices, step_t_index, :], zh[indices, step_t_index, :]],
        axis=1,
    )
    return np.ascontiguousarray(np.concatenate([h1, ht], axis=1), dtype=np.float32)


def semantic_step_index(step, post_update):
    return step - 1 if post_update else step


def post_update_config(config):
    return replace(
        config,
        train_npz=os.path.splitext(config.train_npz)[0] + "_post.npz",
        test_npz=os.path.splitext(config.test_npz)[0] + "_post.npz",
    )


def make_loader(features, labels, batch_size, shuffle, device):
    dataset = TensorDataset(
        torch.from_numpy(features),
        torch.from_numpy(np.asarray(labels, dtype=np.float32)),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


def infer(model, features, labels, batch_size, device):
    loader = make_loader(features, labels, batch_size, False, device)
    all_logits = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for feature_batch, label_batch in loader:
            logits = model(feature_batch.to(device, non_blocking=True))
            all_logits.append(logits.float().cpu().numpy())
            all_labels.append(label_batch.numpy())
    logits = np.concatenate(all_logits).astype(np.float64)
    y_true = np.concatenate(all_labels).astype(np.int64)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))
    return y_true, logits, probabilities


def codelength_bits(y_true, logits):
    nats = np.logaddexp(0.0, logits) - y_true * logits
    return float(nats.sum() / math.log(2.0))


def evaluate(model, val_features, val_labels, test_features, test_labels, args, device):
    y_val, _, p_val = infer(
        model, val_features, val_labels, args.eval_batch_size, device
    )
    y_test, test_logits, p_test = infer(
        model, test_features, test_labels, args.eval_batch_size, device
    )
    opt_t_acc, opt_t_prec, opt_t_rec = select_thresholds(y_val, p_val)
    metrics_acc = threshold_metrics(y_test, p_test, opt_t_acc)
    metrics_prec = threshold_metrics(y_test, p_test, opt_t_prec)
    metrics_rec = threshold_metrics(y_test, p_test, opt_t_rec)
    pred_test = (p_test >= 0.5).astype(np.int64)
    confidence = np.maximum(p_test, 1.0 - p_test)
    selective_mask = confidence >= 0.95
    selective_accuracy = (
        accuracy_score(y_test[selective_mask], pred_test[selective_mask])
        if selective_mask.any()
        else 0.0
    )
    oracle_accuracy = max(
        accuracy_score(y_test, p_test >= threshold)
        for threshold in np.linspace(0.0, 1.0, 1000)
    )
    total_bits = codelength_bits(y_test, test_logits)
    return {
        "validation_total": int(len(y_val)),
        "validation_positives": int(y_val.sum()),
        "validation_negatives": int(len(y_val) - y_val.sum()),
        "validation_auprc": float(average_precision_score(y_val, p_val)),
        "validation_auroc": float(roc_auc_score(y_val, p_val)),
        "validation_accuracy_at_0_5": float(accuracy_score(y_val, p_val >= 0.5)),
        "test_total": int(len(y_test)),
        "test_positives": int(y_test.sum()),
        "test_negatives": int(len(y_test) - y_test.sum()),
        "codelength_bits": total_bits,
        "bits_per_example": total_bits / len(y_test),
        "auprc": float(average_precision_score(y_test, p_test)),
        "auroc": float(roc_auc_score(y_test, p_test)),
        "accuracy_at_0_5": float(accuracy_score(y_test, pred_test)),
        "accuracy_optimized_threshold": float(opt_t_acc),
        "accuracy_optimized_accuracy": float(metrics_acc["acc"]),
        "accuracy_optimized_precision": float(metrics_acc["prec"]),
        "accuracy_optimized_recall": float(metrics_acc["rec"]),
        "precision90_threshold": float(opt_t_prec),
        "precision90_accuracy": float(metrics_prec["acc"]),
        "precision90_precision": float(metrics_prec["prec"]),
        "precision90_recall": float(metrics_prec["rec"]),
        "recall90_threshold": float(opt_t_rec),
        "recall90_accuracy": float(metrics_rec["acc"]),
        "recall90_precision": float(metrics_rec["prec"]),
        "recall90_recall": float(metrics_rec["rec"]),
        "selective_conf_threshold": 0.95,
        "selective_coverage": float(selective_mask.mean()),
        "selective_accuracy": float(selective_accuracy),
        "oracle_max_accuracy": float(oracle_accuracy),
    }


def train_pair_probe(
    train_features,
    train_labels,
    val_features,
    val_labels,
    checkpoint_prefix,
    args,
    device,
):
    set_seed(args.seed)
    model = build_probe(args.probe_type, train_features.shape[1]).to(device)
    train_loader = make_loader(
        train_features, train_labels, args.batch_size, True, device
    )
    val_loader = make_loader(
        val_features, val_labels, args.eval_batch_size, False, device
    )
    positives = int(train_labels.sum())
    negatives = int(len(train_labels) - positives)
    pos_weight = torch.tensor(
        [negatives / max(positives, 1)], dtype=torch.float32, device=device
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    best = {"acc": -1.0, "auprc": -1.0, "auroc": -1.0}
    best_epoch = {name: 0 for name in best}

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for feature_batch, label_batch in train_loader:
            feature_batch = feature_batch.to(device, non_blocking=True)
            label_batch = label_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            amp = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if device.type == "cuda"
                else nullcontext()
            )
            with amp:
                logits = model(feature_batch)
                loss = criterion(logits, label_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        y_val, _, p_val = infer(
            model, val_features, val_labels, args.eval_batch_size, device
        )
        values = {
            "acc": float(accuracy_score(y_val, p_val >= 0.5)),
            "auprc": float(average_precision_score(y_val, p_val)),
            "auroc": float(roc_auc_score(y_val, p_val)),
        }
        print(
            f"  epoch {epoch:02d}/{args.epochs} | "
            f"train CE {total_loss / max(len(train_loader), 1):.4f} | "
            f"val acc {values['acc']:.4f} | val AUPRC {values['auprc']:.4f} | "
            f"val AUROC {values['auroc']:.4f}"
        )
        for metric, value in values.items():
            if value > best[metric]:
                best[metric] = value
                best_epoch[metric] = epoch
                torch.save(model.state_dict(), f"{checkpoint_prefix}_{metric}.pt")

    model.load_state_dict(
        load_state_dict(f"{checkpoint_prefix}_acc.pt", device), strict=True
    )
    model.eval()
    return model, {
        "training_positives": positives,
        "training_negatives": negatives,
        "pos_weight": float(pos_weight.item()),
        "best_validation": best,
        "best_epoch": best_epoch,
        "selection_metric": "validation_accuracy_at_0_5",
    }


def flatten_metrics(prefix, metrics):
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def make_row(task, step, baseline_metrics, pair_metrics, checkpoint):
    row = {
        "dataset": task,
        "step1_index": 1,
        "step_t_index": step,
        "C1_bits_per_example": baseline_metrics["bits_per_example"],
        "C1t_bits_per_example": pair_metrics["bits_per_example"],
        "delta_I_bits_per_example": (
            baseline_metrics["bits_per_example"] - pair_metrics["bits_per_example"]
        ),
        "C1_total_bits": baseline_metrics["codelength_bits"],
        "C1t_total_bits": pair_metrics["codelength_bits"],
        "pair_checkpoint": os.path.abspath(checkpoint),
    }
    row.update(flatten_metrics("h1", baseline_metrics))
    row.update(flatten_metrics("h1_ht", pair_metrics))
    return row


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_information_gain(task, rows, path, probe_type):
    steps = [int(row["step_t_index"]) for row in rows]
    gains = [float(row["delta_I_bits_per_example"]) for row in rows]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(steps, gains, marker="o", linewidth=2.2, color="#2563eb")
    ax.axhline(0.0, color="#6b7280", linestyle="--", linewidth=1.2)
    ax.set_xticks(steps)
    ax.set_xlabel("Outer step t")
    ax.set_ylabel("Conditional predictive information gain (bits/example)")
    probe_label = "logistic" if probe_type == "logistic" else "MLP-112"
    ax.set_title(f"{task.upper()}: conditional predictive information beyond z1 ({probe_label})")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_task(task, config, args, device):
    output_dir = os.path.join(args.output_dir, task)
    metrics_dir = os.path.join(output_dir, "step_metrics")
    checkpoint_dir = os.path.join(args.checkpoint_dir, task)
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    print("\n" + "=" * 84)
    print(f"{task.upper()} CONDITIONAL SOLVABILITY INFORMATION")
    print("=" * 84)
    with np.load(config.train_npz) as train_data:
        zl_train = train_data["raw_latents_L"]
        zh_train = train_data["raw_latents_H"]
        y_train_all = train_data["raw_accuracies"].max(axis=1).astype(np.int64)
        train_timing = str(train_data["latent_timing"]) if "latent_timing" in train_data else "pre"
    with np.load(config.test_npz) as test_data:
        zl_test = test_data["raw_latents_L"]
        zh_test = test_data["raw_latents_H"]
        y_test = test_data["raw_accuracies"].max(axis=1).astype(np.int64)
        test_timing = str(test_data["latent_timing"]) if "latent_timing" in test_data else "pre"

    expected_timing = "post" if args.post_update else "pre"
    if train_timing != expected_timing or test_timing != expected_timing:
        raise ValueError(
            f"Expected {expected_timing!r} latent timing, got train={train_timing!r}, "
            f"test={test_timing!r}"
        )

    if zl_train.shape[1] != zh_train.shape[1]:
        raise ValueError(f"Outer zL/zH lengths differ: {zl_train.shape}, {zh_train.shape}")
    if zl_train.shape[1] != 16:
        raise ValueError(f"Expected 16 stored outer indices, found {zl_train.shape[1]}")
    if zl_test.shape[1:] != zl_train.shape[1:] or zh_test.shape[1:] != zh_train.shape[1:]:
        raise ValueError("Train/test latent shapes are incompatible")
    positives = int(y_test.sum())
    negatives = int(len(y_test) - positives)
    if positives != negatives:
        raise ValueError(
            f"Held-out test set must be balanced; found {positives} positive / {negatives} negative"
        )

    source_split = verify_source_split(config)
    print(
        "Physical source split: "
        f"{source_split['train_task_groups']} train groups / "
        f"{source_split['test_task_groups']} test groups / 0 overlapping"
    )

    groups = load_task_ids(config.train_dir, len(y_train_all))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=args.seed)
    train_idx, val_idx = next(splitter.split(zl_train, y_train_all, groups=groups))
    if set(groups[train_idx]).intersection(groups[val_idx]):
        raise ValueError("Grouped train/validation split leaked a base-task identity")
    split_path = os.path.join(output_dir, "split_indices.npz")
    if os.path.exists(split_path) and not args.force:
        with np.load(split_path) as saved_split:
            saved_train = np.asarray(saved_split["train_idx"], dtype=np.int64)
            saved_val = np.asarray(saved_split["val_idx"], dtype=np.int64)
        if not np.array_equal(train_idx, saved_train) or not np.array_equal(val_idx, saved_val):
            raise ValueError(
                f"Existing split {split_path} differs from the reconstructed seed-{args.seed} split"
            )
    np.savez_compressed(split_path, train_idx=train_idx, val_idx=val_idx)
    print(
        f"Train/val/test: {len(train_idx)} / {len(val_idx)} / {len(y_test)} | "
        f"test labels {positives}/{negatives}"
    )

    all_test_idx = np.arange(len(y_test))
    baseline_checkpoint, _ = baseline_paths(config, args.probe_type)
    step1_array_index = semantic_step_index(1, args.post_update)
    baseline_val_features = make_features(zl_train, zh_train, val_idx, step1_array_index)
    baseline_test_features = make_features(zl_test, zh_test, all_test_idx, step1_array_index)
    baseline_model = build_probe(args.probe_type, baseline_val_features.shape[1]).to(device)
    baseline_model.load_state_dict(
        load_state_dict(baseline_checkpoint, device), strict=True
    )
    baseline_metrics = evaluate(
        baseline_model,
        baseline_val_features,
        y_train_all[val_idx],
        baseline_test_features,
        y_test,
        args,
        device,
    )
    baseline_metrics_identity = verify_baseline_provenance(
        config, baseline_metrics, args.probe_type
    )
    print(
        f"Fixed h1 baseline: C1={baseline_metrics['bits_per_example']:.6f} bits/example | "
        f"AUROC={baseline_metrics['auroc']:.4f}"
    )
    del baseline_model, baseline_val_features, baseline_test_features
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rows = []
    step_records = []
    for step in args.steps:
        step_array_index = semantic_step_index(step, args.post_update)
        step_json = os.path.join(metrics_dir, f"step_{step}.json")
        checkpoint_prefix = os.path.join(
            checkpoint_dir, f"best_h1_step{step}_{args.probe_type}"
        )
        selected_checkpoint = f"{checkpoint_prefix}_acc.pt"
        signature, signature_hash = experiment_signature(
            task, config, step, train_idx, val_idx, args
        )
        if os.path.exists(step_json) and not args.force:
            print(f"Step {step}: reusing completed {step_json}")
            with open(step_json, "r", encoding="utf-8") as file:
                record = json.load(file)
            if record.get("experiment_signature_sha256") != signature_hash:
                raise ValueError(
                    f"Cached result {step_json} does not match the current experiment. "
                    "Use --force only after reviewing the changed configuration."
                )
            if not os.path.exists(record.get("checkpoint", "")):
                raise FileNotFoundError(
                    f"Cached result {step_json} references a missing checkpoint"
                )
            pair_metrics = record["pair_metrics"]
        else:
            print(f"\nStep {step}: training {args.probe_type} on [h1; h{step}]")
            train_features = make_features(
                zl_train, zh_train, train_idx, step1_array_index, step_array_index
            )
            val_features = make_features(
                zl_train, zh_train, val_idx, step1_array_index, step_array_index
            )
            test_features = make_features(
                zl_test, zh_test, all_test_idx, step1_array_index, step_array_index
            )
            model, training = train_pair_probe(
                train_features,
                y_train_all[train_idx],
                val_features,
                y_train_all[val_idx],
                checkpoint_prefix,
                args,
                device,
            )
            pair_metrics = evaluate(
                model,
                val_features,
                y_train_all[val_idx],
                test_features,
                y_test,
                args,
                device,
            )
            record = {
                "dataset": task,
                "step1_index": 1,
                "step_t_index": step,
                "step1_array_index": step1_array_index,
                "step_t_array_index": step_array_index,
                "representation": "[zL,1; zH,1; zL,t; zH,t]",
                "checkpoint": os.path.abspath(selected_checkpoint),
                "experiment_signature": signature,
                "experiment_signature_sha256": signature_hash,
                "training": training,
                "baseline_metrics": baseline_metrics,
                "pair_metrics": pair_metrics,
                "delta_I_bits_per_example": (
                    baseline_metrics["bits_per_example"]
                    - pair_metrics["bits_per_example"]
                ),
            }
            with open(step_json, "w", encoding="utf-8") as file:
                json.dump(record, file, indent=2)
                file.write("\n")
            del model, train_features, val_features, test_features
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        row = make_row(
            task, step, baseline_metrics, pair_metrics, selected_checkpoint
        )
        rows.append(row)
        step_records.append(record)
        print(
            f"Step {step}: C1,t={pair_metrics['bits_per_example']:.6f} | "
            f"delta I={row['delta_I_bits_per_example']:.6f} bits/example | "
            f"AUROC={pair_metrics['auroc']:.4f}"
        )
        write_csv(os.path.join(output_dir, "conditional_information.partial.csv"), rows)

    csv_path = os.path.join(output_dir, "conditional_information.csv")
    plot_path = os.path.join(output_dir, "conditional_information_gain.png")
    json_path = os.path.join(output_dir, "results.json")
    if args.merge_existing and os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8", newline="") as file:
            existing_rows = list(csv.DictReader(file))
        merged = {int(row["step_t_index"]): row for row in existing_rows}
        merged.update({int(row["step_t_index"]): row for row in rows})
        rows = [merged[step] for step in sorted(merged)]
    write_csv(csv_path, rows)
    plot_information_gain(task, rows, plot_path, args.probe_type)
    results = {
        "dataset": task,
        "task_config": asdict(config),
        "representation_h1": "[zL,1; zH,1]",
        "representation_pair": "[zL,1; zH,1; zL,t; zH,t]",
        "stored_index_convention": (
            "post-update indices 0..15 represent semantic steps 1..16"
            if args.post_update
            else "legacy pre-update indices 1..15 represent semantic steps 1..15"
        ),
        "interpretation": "probe-accessible conditional information gain, not exact Shannon conditional mutual information",
        "probe_type": args.probe_type,
        "architecture": architecture_description(args.probe_type),
        "training_loss": "weighted BCEWithLogitsLoss using train-fold class ratio",
        "heldout_codelength": "summed unweighted BCEWithLogitsLoss / ln(2)",
        "checkpoint_selection": "highest validation accuracy at threshold 0.5",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "seed": args.seed,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "split_indices": os.path.abspath(split_path),
        "split_sha256": split_digest(train_idx, val_idx),
        "source_split_verification": source_split,
        "baseline_checkpoint": os.path.abspath(baseline_checkpoint),
        "baseline_checkpoint_sha256": sha256_file(baseline_checkpoint),
        "baseline_metrics_artifact": baseline_metrics_identity,
        "baseline_metrics": baseline_metrics,
        "computed_step_indices": args.steps,
        "reported_step_indices": [int(row["step_t_index"]) for row in rows],
        "reported_rows": rows,
        "steps": step_records,
    }
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
        file.write("\n")
    print(f"Saved: {os.path.abspath(csv_path)}")
    print(f"Saved: {os.path.abspath(plot_path)}")
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Measure probe-accessible solvability information in h_t conditional on h_1."
    )
    parser.add_argument("--probe-type", choices=["mlp", "logistic"], default="mlp")
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=sorted(TASKS))
    parser.add_argument("--steps", nargs="+", type=int, default=list(range(2, 16)))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument(
        "--output-dir", default=None
    )
    parser.add_argument(
        "--checkpoint-dir", default=None
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--post-update",
        action="store_true",
        help="Use *_post.npz files, where array index 0 is semantic outer step 1.",
    )
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Merge newly computed timesteps into an existing conditional_information.csv.",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        suffix = "" if args.probe_type == "mlp" else "_logistic"
        args.output_dir = f"results/conditional_solvability_information{suffix}"
    if args.checkpoint_dir is None:
        suffix = "" if args.probe_type == "mlp" else "_logistic"
        args.checkpoint_dir = f"checkpoints/conditional_solvability_information{suffix}"

    if sorted(set(args.steps)) != args.steps:
        parser.error("--steps must be unique and sorted")
    max_step = 16 if args.post_update else 15
    if any(step < 2 or step > max_step for step in args.steps):
        parser.error(f"--steps must be within semantic outer steps 2..{max_step}")
    if args.epochs != 20:
        parser.error("This matched experiment requires exactly --epochs 20")
    if args.batch_size != 32:
        parser.error("This matched experiment requires exactly --batch-size 32")
    if args.seed != 1337:
        parser.error("This matched experiment requires exactly --seed 1337")
    if not math.isclose(args.lr, 1e-4, rel_tol=0.0, abs_tol=1e-12):
        parser.error("This matched experiment requires exactly --lr 1e-4")
    if not math.isclose(args.weight_decay, 1e-2, rel_tol=0.0, abs_tol=1e-12):
        parser.error("This matched experiment requires exactly --weight-decay 1e-2")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Probe: {args.probe_type}; {architecture_description(args.probe_type)}")
    for task in args.tasks:
        config = post_update_config(TASKS[task]) if args.post_update else TASKS[task]
        run_task(task, config, args, device)


if __name__ == "__main__":
    main()
