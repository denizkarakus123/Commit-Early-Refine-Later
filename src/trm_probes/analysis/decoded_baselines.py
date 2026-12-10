"""Compare first decoded answers with the existing mean-pooled step-1 MLP-112."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from trm_probes.data.collect_outer import build_config, read_metadata, strip_checkpoint_prefixes
from trm_probes.analysis.input_features import example_puzzle_ids
from trm_probes.analysis.sudoku_prequential import VectorizedMLP112
from trm_probes.analysis.input_baselines import TASKS, checkpoint_path, train_group
from trm_probes.analysis.inference import atomic_json, identity, model_config, move_carry
from trm_probes.analysis.metrics import metric_values, write_csv
from trm_probes.data.groups import load_task_ids


NAMES = {"outer_step1": "Mean-pooled step-1 zL + zH",
         "decoded_flat": "Decoded answer, flattened one-hot",
         "decoded_histogram": "Decoded answer, mean one-hot"}
METRICS = ("auroc", "auprc", "accuracy_at_0_5", "bce_bits_per_example",
           "accuracy_at_validation_threshold")


def load_reference(folder, split, selected):
    with np.load(folder / f"probe_{split}_latents_post.npz") as saved:
        if (str(saved["latent_timing"]) != "post" or str(saved["pooling"]) != "mean"
                or not np.array_equal(saved["outer_step_numbers"], np.arange(1, 17))):
            raise ValueError("Expected corrected mean-pooled post-update states 1..16")
        accuracy = saved["raw_accuracies"][selected]
        low = saved["raw_latents_L"][:, 0].copy()[selected].astype(np.float32)
        high = saved["raw_latents_H"][:, 0].copy()[selected].astype(np.float32)
    return accuracy.max(axis=1).astype(np.int64), accuracy[:, 0].astype(bool), low, high


def decode_head(high, weight, device, tail_head_size=8):
    # Preserve the historical eight-example BF16 output-head GEMM shape.
    predictions = []
    for start in range(0, len(high), 8):
        chunk = high[start:start + 8]
        count = len(chunk)
        if count < tail_head_size:
            chunk = torch.cat([chunk, chunk[:1].expand(tail_head_size - count, -1, -1)])
        predictions.append(F.linear(chunk, weight)[:count, 16:].argmax(dim=-1))
    return torch.cat(predictions).cpu().numpy().astype(np.uint8)


def collect_answers(root, task, cache, args, device):
    from trm.models.architectures.trm import TinyRecursiveReasoningModel_ACTV1

    folder_name, train_name, test_name = TASKS[task]
    folder = root / "data" / folder_name
    checkpoint = checkpoint_path(root, task)
    token_cache = folder / "step1_attention_token_cache"
    use_tokens = task == "sudoku"
    config_args = model_config(args.collection_batch_size)
    config_args.task = task
    config = build_config(config_args, read_metadata(str(folder / train_name)))
    sources = [checkpoint, folder / "probe_test_balanced_indices.npy"]
    for split, name in (("train", train_name), ("test", test_name)):
        sources += [folder / f"probe_{split}_latents_post.npz"]
        sources += [folder / name / filename for filename in
                    ("all__inputs.npy", "all__labels.npy", "all__puzzle_indices.npy", "all__puzzle_identifiers.npy")]
        if use_tokens:
            sources += [token_cache / f"{split}_{suffix}.npy" for suffix in
                        ("step1_tokens", "source_indices", "labels")]
    signature = {"sources": [identity(path) for path in sources], "config": config,
                 "step": 1, "head_batch_size": 8, "source": "cached_tokens" if use_tokens else "one_outer_update"}
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["signature"] != signature:
            raise ValueError("Answer cache sources/settings changed; use a new cache directory")
    else:
        manifest = {"signature": signature, "splits": {}}
        atomic_json(manifest_path, manifest)
    model, weight = None, None
    for split, name in (("train", train_name), ("test", test_name)):
        data_dir = folder / name
        inputs = np.load(data_dir / "all__inputs.npy", mmap_mode="r")
        selected = np.arange(len(inputs)) if split == "train" else np.load(folder / "probe_test_balanced_indices.npy")
        labels, correct_reference, reference_l, reference_h = load_reference(folder, split, selected)
        tail_head_size = len(inputs) % 8 or 8
        if split == "test" and labels.sum() * 2 != len(labels):
            raise ValueError("Historical test selection is not balanced")
        np.save(cache / f"{split}_source_indices.npy", selected)
        np.save(cache / f"{split}_labels.npy", labels)
        path = cache / f"{split}_answers.npy"
        shape = (len(selected), inputs.shape[1])
        if split not in manifest["splits"]:
            if path.exists():
                raise ValueError(f"Untracked answer cache: {path}")
            answers = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=shape)
            answers.flush()
            del answers
            manifest["splits"][split] = {"processed": 0, "total": len(selected),
                                          "pooled_max_abs_error": 0.0, "outcome_mismatches": 0,
                                          "historical_batch_fallbacks": 0, "collection_seconds": 0.0}
            atomic_json(manifest_path, manifest)
        progress = manifest["splits"][split]
        if progress["processed"] == len(selected):
            print(f"Reusing {task} {split} decoded answers ({len(selected)})", flush=True)
            continue
        solutions = np.load(data_dir / "all__labels.npy", mmap_mode="r")
        if use_tokens:
            token_manifest = json.loads((token_cache / "manifest.json").read_text())
            if token_manifest["splits"][split]["processed"] != len(selected):
                raise ValueError("Incomplete source token cache")
            for suffix, expected in (("source_indices", selected), ("labels", labels)):
                if not np.array_equal(np.load(token_cache / f"{split}_{suffix}.npy"), expected):
                    raise ValueError("Source token cache membership/labels differ")
            tokens = np.load(token_cache / f"{split}_step1_tokens.npy", mmap_mode="r")
        else:
            puzzle_ids = example_puzzle_ids(data_dir, len(inputs))
        if weight is None:
            state = strip_checkpoint_prefixes(torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True))
            if not use_tokens:
                model = TinyRecursiveReasoningModel_ACTV1(config).to(device).eval()
                model.load_state_dict(state, strict=True)
            weight = state["inner.lm_head.weight"].to(device).clone()
            del state
        answers = np.lib.format.open_memmap(path, mode="r+")
        if answers.shape != shape or answers.dtype != np.uint8:
            raise ValueError("Unexpected answer-cache shape/dtype")
        started, initial = time.perf_counter(), progress["processed"]

        def extract(indices):
            batch = {"inputs": torch.from_numpy(inputs[indices].astype(np.int64)).to(device),
                     "puzzle_identifiers": torch.from_numpy(puzzle_ids[indices].astype(np.int64)).to(device)}
            carry, _ = model(move_carry(model.initial_carry(batch), device), batch)
            return carry.inner_carry.z_L.float(), carry.inner_carry.z_H.float()

        for start in range(initial, len(selected), args.collection_batch_size):
            end = min(start + args.collection_batch_size, len(selected))
            indices = selected[start:end]
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                enabled=device.type == "cuda"):
                if use_tokens:
                    states = torch.from_numpy(np.array(tokens[start:end], copy=True)).to(device)
                    low, high = states[:, :, :512], states[:, :, 512:]
                else:
                    low, high = extract(indices)
                predicted = decode_head(high, weight, device, tail_head_size)
                pooled_l = low.mean(dim=1).cpu().numpy().astype(np.float16).astype(np.float32)
                pooled_h = high.mean(dim=1).cpu().numpy().astype(np.float16).astype(np.float32)
                error = max(float(np.max(np.abs(pooled_l - reference_l[start:end]))),
                            float(np.max(np.abs(pooled_h - reference_h[start:end]))))
                targets = solutions[indices]
                correct = np.all((predicted == targets) | (targets == 0), axis=1) & (targets != 0).any(axis=1)
                mismatches = int(np.count_nonzero(correct != correct_reference[start:end]))
                if not use_tokens and (error > 0.002 or mismatches):
                    lows, highs = zip(*(extract(indices[offset:offset + 8]) for offset in range(0, len(indices), 8)))
                    low, high = torch.cat(lows), torch.cat(highs)
                    predicted = decode_head(high, weight, device, tail_head_size)
                    pooled_l = low.mean(dim=1).cpu().numpy().astype(np.float16).astype(np.float32)
                    pooled_h = high.mean(dim=1).cpu().numpy().astype(np.float16).astype(np.float32)
                    error = max(float(np.max(np.abs(pooled_l - reference_l[start:end]))),
                                float(np.max(np.abs(pooled_h - reference_h[start:end]))))
                    correct = np.all((predicted == targets) | (targets == 0), axis=1) & (targets != 0).any(axis=1)
                    mismatches = int(np.count_nonzero(correct != correct_reference[start:end]))
                    progress["historical_batch_fallbacks"] += 1
                if error > 0.002 or mismatches:
                    raise ValueError(f"{task} {split}: step-1 mismatch: mean error={error}, outcomes={mismatches}")
                answers[start:end] = predicted
            answers.flush()
            progress["processed"] = end
            progress["pooled_max_abs_error"] = max(progress["pooled_max_abs_error"], error)
            progress["outcome_mismatches"] += mismatches
            progress["collection_seconds"] += time.perf_counter() - started
            started = time.perf_counter()
            atomic_json(manifest_path, manifest)
            if end == len(selected) or (end - initial) % (args.collection_batch_size * 10) == 0:
                print(f"Decode {task} {split}: {end}/{len(selected)} | {progress['collection_seconds']:.1f}s | "
                      f"pooled error={progress['pooled_max_abs_error']:.6g}", flush=True)
        del answers, low, high, reference_l, reference_h
        if use_tokens:
            del tokens, states
    del model, weight
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return manifest


def encode_answers(train, test, task):
    raw_vocab = 11 if task == "sudoku" else 12
    counts = {split: np.bincount(tokens.reshape(-1), minlength=raw_vocab).tolist()
              for split, tokens in (("train", train), ("balanced_test", test))}
    if min(int(train.min()), int(test.min())) < 0 or max(int(train.max()), int(test.max())) >= raw_vocab:
        raise ValueError("Decoded token outside the model vocabulary")
    digits_only = task == "sudoku" and all(sum(values[:2]) == 0 for values in counts.values())
    classes = list(range(2, 11)) if digits_only else list(range(raw_vocab))
    mapped = [tokens.astype(np.int64) - (2 if digits_only else 0) for tokens in (train, test)]
    histograms = [np.stack([(tokens == value).mean(axis=1) for value in range(len(classes))], axis=1).astype(np.float32)
                  for tokens in mapped]
    for histogram in histograms:
        np.testing.assert_allclose(histogram.sum(axis=1), 1.0, atol=1e-6)
    return mapped, histograms, {"vocab_size": len(classes), "class_token_ids": classes,
                                "raw_predicted_token_counts": counts, "positions": train.shape[1],
                                "sudoku_all_predictions_are_digits": digits_only if task == "sudoku" else None,
                                "normalization": "one-hot frequencies over every output position; no feature scaling"}


def verify_checkpoint(state, values, logits, token_view, vocab_size, batch_size, device):
    dimension = values.shape[1] * vocab_size if token_view else values.shape[1]
    model = VectorizedMLP112(1, dimension, seed=0).to(device).eval()
    model.load_state_dict(state, strict=True)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            x = torch.from_numpy(values[start:start + batch_size]).to(device)
            if token_view:
                x = F.one_hot(x.long(), num_classes=vocab_size).flatten(1).float()
            chunks.append(model(x.unsqueeze(0))[0].cpu().numpy())
    error = float(np.max(np.abs(np.concatenate(chunks) - logits)))
    if error > 5e-5:
        raise ValueError(f"Reloaded probe differs from stored logits: {error}")
    return error


def run_probes(root, task, cache, output, args, device):
    folder_name, train_name, test_name = TASKS[task]
    folder = root / "data" / folder_name
    train, test = [np.load(cache / f"{split}_answers.npy") for split in ("train", "test")]
    labels, test_labels = [np.load(cache / f"{split}_labels.npy") for split in ("train", "test")]
    selected = np.load(folder / "probe_test_balanced_indices.npy")
    with np.load(folder / "probe_test_balanced_latents_post.npz") as saved:
        if not np.array_equal(test_labels, saved["raw_accuracies"].max(axis=1).astype(np.int64)):
            raise ValueError("Balanced latent/decoded-label mismatch")
    mapped, histograms, encoding = encode_answers(train, test, task)
    task_output = output / task
    task_output.mkdir(parents=True, exist_ok=True)
    atomic_json(task_output / "encoding.json", encoding)
    groups = load_task_ids(str(folder / train_name), len(labels))
    test_groups = load_task_ids(str(folder / test_name), len(np.load(folder / test_name / "all__inputs.npy", mmap_mode="r")))
    if task == "arc" and np.intersect1d(groups, test_groups).size:
        raise ValueError("ARC base tasks cross training/test boundaries")
    for seed in args.seeds:
        baseline_dir = root / args.baseline_dir / task / f"seed_{seed}"
        with np.load(baseline_dir / "split_indices.npz") as saved:
            train_idx, val_idx = saved["train_idx"], saved["val_idx"]
        if (not np.array_equal(np.sort(np.concatenate([train_idx, val_idx])), np.arange(len(labels)))
                or np.intersect1d(groups[train_idx], groups[val_idx]).size):
            raise ValueError("Invalid saved grouped training/validation split")
        split_hash = hashlib.sha256(train_idx.tobytes() + val_idx.tobytes()).hexdigest()
        reference = json.loads((baseline_dir / "outer_step1.json").read_text())
        if reference["split_sha256"] != split_hash:
            raise ValueError("Reference probe uses a different split")
        with np.load(baseline_dir / "outer_step1_predictions.npz") as saved:
            if not np.array_equal(saved["labels"][selected], test_labels):
                raise ValueError("Reference latent probe has different test labels/order")
            reference_metrics = metric_values(test_labels, saved["logits"][selected], reference["threshold"])
        for metric in METRICS:
            if not np.isclose(reference_metrics[metric], reference["metrics"]["balanced"][metric], atol=1e-9):
                raise ValueError("Reference test metrics cannot be reproduced")
        seed_dir = task_output / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        for condition, values, token_view in (("decoded_flat", mapped, True), ("decoded_histogram", histograms, False)):
            path = seed_dir / f"{condition}.json"
            if path.exists():
                print(f"Reusing {task} seed {seed} {condition}", flush=True)
                continue
            print(f"\nTrain {task} seed {seed}: {condition}", flush=True)
            name = "input_onehot" if token_view else condition
            result = train_group([name], [values[0]], [values[1]], labels, train_idx, val_idx,
                                 seed, args, device, encoding["vocab_size"], return_state_dict=True)[name]
            logits, state = result.pop("logits"), result.pop("state_dict")
            torch.save(state, seed_dir / f"{condition}.pt")
            state = torch.load(seed_dir / f"{condition}.pt", map_location="cpu", weights_only=True)
            error = verify_checkpoint(state, values[1], logits, token_view, encoding["vocab_size"], args.eval_batch_size, device)
            np.savez_compressed(seed_dir / f"{condition}_predictions.npz", logits=logits, labels=test_labels,
                                source_indices=selected)
            metrics = metric_values(test_labels, logits, result["threshold"])
            record = {"dataset": task, "seed": seed, "condition": condition, "split_sha256": split_hash,
                      "train_examples": len(train_idx), "validation_examples": len(val_idx),
                      "test_examples": len(test_labels), "test_positives": int(test_labels.sum()),
                      "checkpoint_reload_max_abs_error": error, **result, "metrics": metrics}
            atomic_json(path, record)
            print(f"  Balanced AUROC={metrics['auroc']:.6f}, accuracy={metrics['accuracy_at_0_5']:.4%}", flush=True)


def summarize(root, output, args):
    rows = []
    for task in args.tasks:
        for seed in args.seeds:
            reference = json.loads((root / args.baseline_dir / task / f"seed_{seed}" / "outer_step1.json").read_text())
            for condition in NAMES:
                if condition == "outer_step1":
                    record, metrics = reference, reference["metrics"]["balanced"]
                else:
                    path = output / task / f"seed_{seed}" / f"{condition}.json"
                    if not path.exists():
                        continue
                    record = json.loads(path.read_text())
                    metrics = record["metrics"]
                rows.append({"dataset": task, "seed": seed, "condition": condition,
                             "input_dim": record["input_dim"], "parameters": record["parameters"],
                             "test_examples": (metrics["n_examples"] if condition == "outer_step1" else record["test_examples"]),
                             "test_positives": (metrics["n_positives"] if condition == "outer_step1" else record["test_positives"]),
                             "best_epoch": record["best_epoch"], "best_validation_accuracy": record["best_validation_accuracy"],
                             "validation_threshold": record["threshold"], **{metric: metrics[metric] for metric in METRICS}})
    write_csv(output / "per_seed_results.csv", rows)
    aggregates = []
    for task in args.tasks:
        for condition in NAMES:
            selected = [row for row in rows if row["dataset"] == task and row["condition"] == condition]
            if not selected:
                continue
            row = {"dataset": task, "condition": condition, "num_seeds": len(selected),
                   "input_dim": selected[0]["input_dim"], "parameters": selected[0]["parameters"]}
            for metric in METRICS:
                values = np.array([value[metric] for value in selected])
                row[metric + "_mean"] = float(values.mean())
                row[metric + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            aggregates.append(row)
    write_csv(output / "comparison.csv", aggregates)
    lines = ["# Decoded Step-1 Answers as Solvability Probes", "",
             "Predict whether frozen TRM ever solves an example in actual outer steps 1..16, using only its "
             "argmax answer after actual step 1 (post-update index 0). Compare flattened one-hot and mean "
             "one-hot frequencies with the existing mean-pooled zL+zH step-1 probe. No logits/confidences, "
             "future states, true answer dimensions, masks, or solution features enter the decoded inputs.", "",
             "Both decoded formats reuse the original MLP-112 trainer: Linear(D,112) -> ReLU -> Linear(112,1), "
             f"{args.epochs} epochs, batch {args.batch_size}, AdamW lr={args.lr:g}, weight_decay={args.weight_decay:g}, "
             "training-fold pos_weight=negative/positive, clipping 1, CUDA bfloat16 training, and best validation "
             "accuracy at 0.5 (first epoch wins ties). No normalization/dropout. Exact saved grouped 90/10 "
             f"splits and seeds {args.seeds}; historical balanced held-out membership/order retained. "
             "All reference latent results are reused rather than retrained. Standard deviations below are "
             "sample standard deviations over seeds, not test-sampling confidence intervals.", "",
             "Sudoku uses 9 digit channels if every prediction is a digit; otherwise it explicitly retains "
             "all 11 vocabulary classes. ARC always retains all 12 classes including PAD/EOS at all 900 "
             "positions, avoiding ground-truth cropping. Histograms are frequencies, not counts. No scaling "
             "is applied to either encoding. See per-dataset encoding.json for actual token counts.", "",
             "Sudoku answers are decoded from previously audited full-precision token caches. ARC runs only "
             "one frozen outer update with the original checkpoint, H=3/L=6. Output heads use historical "
             "eight-example BF16 batches. Solution arrays are accessed only to audit agreement with saved "
             "step-1 exact correctness; they never form features or replace the frozen ever-solved labels. "
             "Collection manifests report agreement and resumable progress.", "",
             "| Dataset | Probe input | Dimensions | Parameters | AUROC | Accuracy at 0.5 |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in aggregates:
        lines.append(f"| {row['dataset']} | {NAMES[row['condition']]} | {row['input_dim']} | {row['parameters']:,} | "
                     f"{row['auroc_mean']:.4f} +/- {row['auroc_std']:.4f} | "
                     f"{100 * row['accuracy_at_0_5_mean']:.2f}% +/- {100 * row['accuracy_at_0_5_std']:.2f} pp |")
    lines += ["", "This tests accessibility from the decoded answer, not equivalence of information content. "
              "Argmax discards uncertainty; decoded features omit zL and prefix states. Equal hidden width "
              "does not imply equal parameter counts, and histogram pooling destroys spatial information.", "",
              "Reproduce: `python scripts/run_decoded_answer_step1.py` (completed collection/probes are reused). "
              "Raw logits, selected weights, per-seed training histories, aggregate CSV, and a comparison plot "
              "are saved alongside this document."]
    lines += ["", "## Collection and Split Audit", "",
              "| Dataset | Split | Examples | Collected | Maximum pooled-state error | Step-1 outcome mismatches |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for task in args.tasks:
        manifest_path = root / "data" / TASKS[task][0] / "decoded_step1_answer_cache" / "manifest.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text())
        for split, diagnostic in manifest["splits"].items():
            lines.append(f"| {task} | {split} | {diagnostic['total']} | {diagnostic['processed']} | "
                         f"{diagnostic['pooled_max_abs_error']:.6g} | {diagnostic['outcome_mismatches']} |")
    lines += ["", "The test entries above are the historical balanced subsets: ARC 4,756 (2,378 positives), "
              "Sudoku 12,168 (6,084 positives). Training-pool sizes are ARC 42,441 and Sudoku 20,000, before "
              "the existing per-seed grouped validation split. Final partial test head batches are padded "
              "to the historical head shape; the original native training-tail shape is retained. "
              "Padding examples are discarded before any features or metrics are produced."]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, len(args.tasks), figsize=(5 * len(args.tasks), 3.6), constrained_layout=True, squeeze=False)
    for ax, task in zip(axes[0], args.tasks):
        selected = [row for row in aggregates if row["dataset"] == task]
        ax.bar(np.arange(len(selected)), [row["auroc_mean"] for row in selected],
               yerr=[row["auroc_std"] for row in selected], capsize=4, color=["#355c7d", "#d18a36", "#50927a"][:len(selected)])
        ax.set_xticks(np.arange(len(selected)), ["Step-1 latents", "Decoded flat", "Decoded histogram"][:len(selected)], rotation=15)
        ax.axhline(0.5, color="0.6", linestyle="--", linewidth=1)
        ax.set_ylim(0.45, 1.0)
        ax.set_ylabel("Balanced test AUROC")
        ax.set_title(task.upper() if task == "arc" else "Sudoku")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "auroc_comparison.png", dpi=180)
    plt.close(fig)
    print("\n" + "\n".join(lines[lines.index("| Dataset | Probe input | Dimensions | Parameters | AUROC | Accuracy at 0.5 |"):][:len(aggregates) + 2]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=["arc", "sudoku"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1337, 1338, 1339])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--collection-batch-size", type=int, default=32)
    parser.add_argument("--baseline-dir", default="results/input_difficulty_baselines_mlp112")
    parser.add_argument("--output-dir", default="runs/decoded_answer_step1")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.collection_batch_size <= 0 or args.collection_batch_size % 8:
        parser.error("--collection-batch-size must be a positive multiple of 8")
    root = Path.cwd()
    output = root / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    signature = {key: value for key, value in vars(args).items() if key not in ("tasks", "collect_only", "summarize_only")}
    baseline_config = json.loads((root / args.baseline_dir / "config.json").read_text())
    for key in ("epochs", "batch_size", "eval_batch_size", "lr", "weight_decay"):
        if getattr(args, key) != baseline_config[key]:
            raise ValueError(f"{key} differs from existing baseline protocol")
    if config_path.exists() and json.loads(config_path.read_text()) != signature:
        raise ValueError("Existing results use different settings; choose a new --output-dir")
    atomic_json(config_path, signature)
    if args.summarize_only:
        summarize(root, output, args)
        return
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; actual outer step 1; MLP-112/ReLU; seeds {args.seeds}", flush=True)
    for task in args.tasks:
        folder = root / "data" / TASKS[task][0]
        cache = folder / "decoded_step1_answer_cache"
        collect_answers(root, task, cache, args, device)
        if not args.collect_only:
            run_probes(root, task, cache, output, args, device)
            summarize(root, output, args)
    if not args.collect_only:
        print(f"Saved comparison: {output / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
