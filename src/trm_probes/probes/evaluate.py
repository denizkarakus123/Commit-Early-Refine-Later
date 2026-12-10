import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

from trm_probes.data.groups import load_task_ids
from trm_probes.probes.train import LatentDataset, build_model, load_split_indices, load_state_dict, model_tag


def get_inference_probs(model, loader, device):
    model.eval()
    all_y, all_p = [], []
    with torch.no_grad():
        for zl, zh, y in loader:
            logits = model(zl.to(device), zh.to(device))
            p = torch.sigmoid(logits).detach().cpu().numpy()
            all_p.append(p)
            all_y.append(y.cpu().numpy())

    if not all_y:
        return np.array([]), np.array([])
    return np.concatenate(all_y), np.concatenate(all_p)


def plot_threshold_sweep(y_true, p_pred, title, plot_path, opt_t_acc=None):
    thresholds_sweep = np.linspace(0.01, 0.99, 100)
    acc_list, prec_list, rec_list = [], [], []

    for threshold in thresholds_sweep:
        y_pred_bin = (p_pred >= threshold).astype(int)
        acc_list.append(accuracy_score(y_true, y_pred_bin))
        prec_list.append(precision_score(y_true, y_pred_bin, zero_division=0))
        rec_list.append(recall_score(y_true, y_pred_bin, zero_division=0))

    plt.figure(figsize=(10, 6))
    plt.plot(thresholds_sweep, acc_list, label="Accuracy", linewidth=2, color="black")
    plt.plot(thresholds_sweep, prec_list, label="Precision", linewidth=2, color="tab:blue")
    plt.plot(thresholds_sweep, rec_list, label="Recall", linewidth=2, color="tab:orange")

    if opt_t_acc is not None:
        plt.axvline(x=opt_t_acc, color="gray", linestyle=":", label=f"Max Acc Threshold ({opt_t_acc:.2f})")

    plt.title(title)
    plt.xlabel("Probability Threshold (T)")
    plt.ylabel("Score")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=4)
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"-> Saved threshold plot to {os.path.abspath(plot_path)}")


def plot_probability_histogram(y_true, p_pred, title, plot_path, opt_t_acc=None):
    plt.figure(figsize=(10, 6))
    plt.hist(p_pred[y_true == 0], bins=50, alpha=0.6, color="tab:red", label="True: Unsolvable")
    plt.hist(p_pred[y_true == 1], bins=50, alpha=0.6, color="tab:green", label="True: Solvable")

    if opt_t_acc is not None:
        plt.axvline(x=opt_t_acc, color="gray", linestyle=":", linewidth=2, label=f"Decision Boundary T ({opt_t_acc:.2f})")

    plt.title(title)
    plt.xlabel("Predicted Probability of Solvability")
    plt.ylabel("Frequency")
    plt.xlim(0, 1)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"-> Saved probability histogram to {os.path.abspath(plot_path)}")


def load_dataset(npz_path, data_dir, is_train=False, seed=1337, split_indices=None):
    data = np.load(npz_path, allow_pickle=True)
    zl = data["raw_latents_L"]
    zh = data["raw_latents_H"]
    y = data["raw_accuracies"].max(axis=1).astype(np.int64)

    if not is_train:
        return zl, zh, y

    if split_indices:
        _, val_idx = load_split_indices(split_indices, len(y))
        return zl[val_idx], zh[val_idx], y[val_idx]

    task_id = load_task_ids(data_dir, len(y))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
    _, val_idx = next(gss.split(zl, y, groups=task_id))
    return zl[val_idx], zh[val_idx], y[val_idx]


def threshold_metrics(y_true, p_pred, threshold):
    y_pred = (p_pred >= threshold).astype(int)
    return {
        "acc": accuracy_score(y_true, y_pred),
        "prec": precision_score(y_true, y_pred, zero_division=0),
        "rec": recall_score(y_true, y_pred, zero_division=0),
    }


def select_thresholds(y_true, p_pred):
    thresholds_acc = np.linspace(0.0, 1.0, 1000)
    acc_scores = [accuracy_score(y_true, p_pred >= t) for t in thresholds_acc]
    opt_t_acc = thresholds_acc[int(np.argmax(acc_scores))]

    precisions, recalls, thresholds = precision_recall_curve(y_true, p_pred)
    prec_mask = precisions[:-1] >= 0.90
    rec_mask = recalls[:-1] >= 0.90
    opt_t_prec = thresholds[np.nonzero(prec_mask)[0][0]] if np.any(prec_mask) else thresholds[-1]
    opt_t_rec = thresholds[np.nonzero(rec_mask)[0][-1]] if np.any(rec_mask) else thresholds[0]
    return opt_t_acc, opt_t_prec, opt_t_rec


def main():
    parser = argparse.ArgumentParser(description="Evaluate ARC solvability probes on unseen test data.")
    parser.add_argument("--train-dir", type=str, default="data/arc1concept-aug-1000/probe_train_subset_128")
    parser.add_argument("--test-dir", type=str, default="data/arc1concept-aug-1000/probe_test_subset_128")
    parser.add_argument("--train-npz", type=str, default="data/arc1concept-aug-1000/probe_train_latents.npz")
    parser.add_argument("--test-npz", type=str, default="data/arc1concept-aug-1000/probe_test_latents.npz")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-type", type=str, choices=["logistic", "mlp", "transformer"], default="transformer")
    parser.add_argument("--feature-source", type=str, choices=["both", "zl", "zh"], default="both", help="Use both z_L/z_H, z_L only, or z_H only")
    parser.add_argument("--step-only", type=int, default=None, help="For logistic/MLP probes, use only this outer zl step and matching zh step if present")
    parser.add_argument("--zh-step-only", type=int, default=None, help="Optional independent z_H index paired with --step-only")
    parser.add_argument("--mlp-hidden-dims", type=str, default="112")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--use-deltas", action="store_true")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--plot-prefix", type=str, default=None)
    parser.add_argument("--no-plots", action="store_true", help="Skip threshold/histogram PNG generation")
    parser.add_argument("--metrics-json", type=str, default=None, help="Optional path to write evaluation metrics as JSON")
    parser.add_argument("--predictions-npz", type=str, default=None, help="Optional path to save test labels and probabilities")
    parser.add_argument("--split-indices", type=str, default=None, help="NPZ containing the explicit validation fold indices")
    args = parser.parse_args()

    if args.step_only is not None and args.model_type == "transformer":
        parser.error("--step-only is only supported for --model-type logistic or mlp")
    if args.zh_step_only is not None and args.step_only is None:
        parser.error("--zh-step-only requires --step-only")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = model_tag(args)
    plot_prefix = args.plot_prefix or tag

    print("==========================================================")
    print("        ARC SOLVABILITY PROBE EVALUATION")
    print("==========================================================")
    print(f"Loading {tag} weights from {args.model_path}...")

    print(f"\n[PHASE 1] Reloading train validation split from {args.train_npz}...")
    zl_val, zh_val, y_val = load_dataset(
        args.train_npz,
        args.train_dir,
        is_train=True,
        seed=args.seed,
        split_indices=args.split_indices,
    )
    val_loader = DataLoader(LatentDataset(zl_val, zh_val, y_val), batch_size=128, shuffle=False, num_workers=0)

    model = build_model(args, d_latent=zl_val.shape[-1], T_loaded=zl_val.shape[1], Th_loaded=zh_val.shape[1]).to(device)
    model.load_state_dict(load_state_dict(args.model_path, device))

    y_val_true, p_val_pred = get_inference_probs(model, val_loader, device)
    val_auprc = average_precision_score(y_val_true, p_val_pred)
    val_auroc = roc_auc_score(y_val_true, p_val_pred)
    val_acc_at_05 = accuracy_score(y_val_true, p_val_pred >= 0.5)
    opt_t_acc, opt_t_prec, opt_t_rec = select_thresholds(y_val_true, p_val_pred)
    opt_t_sel_95 = 0.95

    print(f"-> Accuracy-optimized validation threshold: {opt_t_acc:.4f}")
    print(f"-> 90% precision validation threshold:      {opt_t_prec:.4f}")
    print(f"-> 90% recall validation threshold:         {opt_t_rec:.4f}")

    if not args.no_plots:
        plot_threshold_sweep(
            y_val_true,
            p_val_pred,
            title=f"{tag} Validation Performance vs. Threshold",
            plot_path=f"{plot_prefix}_val_threshold_sweep.png",
            opt_t_acc=opt_t_acc,
        )
        plot_probability_histogram(
            y_val_true,
            p_val_pred,
            title=f"{tag} Validation Probability Distribution",
            plot_path=f"{plot_prefix}_val_probability_histogram.png",
            opt_t_acc=opt_t_acc,
        )

    print(f"\n[PHASE 2] Loading isolated test split from {args.test_npz}...")
    zl_test, zh_test, y_test = load_dataset(args.test_npz, args.test_dir, is_train=False, seed=args.seed)
    test_loader = DataLoader(LatentDataset(zl_test, zh_test, y_test), batch_size=128, shuffle=False, num_workers=0)
    y_test_true, p_test_pred = get_inference_probs(model, test_loader, device)

    final_auprc = average_precision_score(y_test_true, p_test_pred)
    final_auroc = roc_auc_score(y_test_true, p_test_pred)
    metrics_acc = threshold_metrics(y_test_true, p_test_pred, opt_t_acc)
    metrics_prec = threshold_metrics(y_test_true, p_test_pred, opt_t_prec)
    metrics_rec = threshold_metrics(y_test_true, p_test_pred, opt_t_rec)

    conf_test = np.maximum(p_test_pred, 1.0 - p_test_pred)
    pred_test = (p_test_pred >= 0.5).astype(int)
    mask_95 = conf_test >= opt_t_sel_95
    coverage_test_95 = mask_95.mean() * 100.0
    sel_acc_test_95 = accuracy_score(y_test_true[mask_95], pred_test[mask_95]) * 100.0 if mask_95.sum() > 0 else 0.0

    oracle_thresholds = np.linspace(0, 1, 1000)
    oracle_max_acc = max(accuracy_score(y_test_true, p_test_pred >= t) for t in oracle_thresholds)
    acc_at_05 = accuracy_score(y_test_true, pred_test)

    metrics_out = {
        "tag": tag,
        "model_type": args.model_type,
        "feature_source": args.feature_source,
        "step_only": args.step_only,
        "mlp_hidden_dims": args.mlp_hidden_dims if args.model_type == "mlp" else None,
        "d_model": args.d_model if args.model_type == "transformer" else None,
        "num_layers": args.num_layers if args.model_type == "transformer" else None,
        "nhead": args.nhead if args.model_type == "transformer" else None,
        "use_deltas": bool(args.use_deltas),
        "validation_total": int(len(y_val_true)),
        "validation_positives": int(y_val_true.sum()),
        "validation_negatives": int(len(y_val_true) - y_val_true.sum()),
        "validation_auprc": float(val_auprc),
        "validation_auroc": float(val_auroc),
        "validation_accuracy_at_0_5": float(val_acc_at_05),
        "test_total": int(len(y_test_true)),
        "test_positives": int(y_test_true.sum()),
        "test_negatives": int(len(y_test_true) - y_test_true.sum()),
        "auprc": float(final_auprc),
        "auroc": float(final_auroc),
        "accuracy_at_0_5": float(acc_at_05),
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
        "selective_conf_threshold": float(opt_t_sel_95),
        "selective_coverage": float(coverage_test_95 / 100.0),
        "selective_accuracy": float(sel_acc_test_95 / 100.0),
        "oracle_max_accuracy": float(oracle_max_acc),
    }

    print("\n==========================================================")
    print("                 FINAL UNSEEN TEST METRICS")
    print("==========================================================")
    print(f"Test positives: {int(y_test_true.sum())} / {len(y_test_true)}")
    print(f"AUPRC: {final_auprc:.4f} | AUROC: {final_auroc:.4f}")
    print(f"Accuracy @ T=0.5: {acc_at_05 * 100:.2f}%")
    print(f"Accuracy-optimized T={opt_t_acc:.4f}: acc={metrics_acc['acc']*100:.2f}%, precision={metrics_acc['prec']*100:.2f}%, recall={metrics_acc['rec']*100:.2f}%")
    print(f"90%-precision T={opt_t_prec:.4f}: acc={metrics_prec['acc']*100:.2f}%, precision={metrics_prec['prec']*100:.2f}%, recall={metrics_prec['rec']*100:.2f}%")
    print(f"90%-recall T={opt_t_rec:.4f}: acc={metrics_rec['acc']*100:.2f}%, precision={metrics_rec['prec']*100:.2f}%, recall={metrics_rec['rec']*100:.2f}%")
    print(f"Selective accuracy @ conf>0.95: coverage={coverage_test_95:.2f}%, acc={sel_acc_test_95:.2f}%")
    print(f"Oracle max test accuracy: {oracle_max_acc * 100:.2f}%")

    if args.metrics_json:
        metrics_dir = os.path.dirname(args.metrics_json)
        if metrics_dir:
            os.makedirs(metrics_dir, exist_ok=True)
        with open(args.metrics_json, "w") as f:
            json.dump(metrics_out, f, indent=2)
        print(f"Saved metrics JSON to {os.path.abspath(args.metrics_json)}")

    if args.predictions_npz:
        predictions_dir = os.path.dirname(args.predictions_npz)
        if predictions_dir:
            os.makedirs(predictions_dir, exist_ok=True)
        np.savez_compressed(args.predictions_npz, y_true=y_test_true, probabilities=p_test_pred)
        print(f"Saved test predictions to {os.path.abspath(args.predictions_npz)}")

    if not args.no_plots:
        print(f"\n[PHASE 3] Generating test plots...")
        plot_threshold_sweep(
            y_test_true,
            p_test_pred,
            title=f"{tag} Test Performance vs. Threshold",
            plot_path=f"{plot_prefix}_test_threshold_sweep.png",
            opt_t_acc=opt_t_acc,
        )
        plot_probability_histogram(
            y_test_true,
            p_test_pred,
            title=f"{tag} Test Probability Distribution",
            plot_path=f"{plot_prefix}_test_probability_histogram.png",
            opt_t_acc=opt_t_acc,
        )


if __name__ == "__main__":
    main()
