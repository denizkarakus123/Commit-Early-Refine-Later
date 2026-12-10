"""Static input, pre-recursion, puzzle-ID and simple-difficulty probe baselines."""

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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from trm_probes.analysis.input_features import difficulty_features, example_puzzle_ids, frozen_embedding_features, self_test
from trm_probes.data.collect_outer import resolve_checkpoint, strip_checkpoint_prefixes, TASK_DEFAULTS
from trm_probes.analysis.sudoku_prequential import VectorizedMLP112, clip_per_model_grad_norm
from trm_probes.analysis.metrics import metric_values, validation_threshold, write_csv
from trm_probes.data.groups import load_task_ids


TASKS = {
    "arc": ("arc1concept-aug-1000", "probe_train_subset_128", "probe_test_subset_128"),
    "sudoku": ("sudoku-extreme-1k-aug-1000", "probe_train_from_test_20000", "probe_test_from_test_20000"),
}
LABELS = {
    "train_prior": "Training-label prior",
    "reset_state_constant": "Reset zL/zH (constant)",
    "input_onehot": "Input grid, spatial one-hot",
    "token_embedding_mean": "Frozen token embeddings, pooled",
    "puzzle_embedding_mean": "Frozen puzzle embedding only",
    "pre_recursion_input_mean": "Pre-recursion input encoding, pooled",
    "difficulty_scalar_logistic": "Area/clue-count logistic",
    "difficulty_features_logistic": "Difficulty descriptors, logistic",
    "difficulty_features_mlp": "Difficulty descriptors, MLP-112",
    "outer_step1": "Outer step 1, zL+zH",
    "outer_step16": "Outer step 16, zL+zH",
}
REPORT_METRICS = ("auroc", "auprc", "accuracy_at_0_5", "bce_bits_per_example", "accuracy_at_validation_threshold")


def checkpoint_path(root, task):
    checkpoint = TASK_DEFAULTS[task]["checkpoint"]
    local = root / "checkpoints" / checkpoint.rsplit("/", 1)[-1]
    return local if local.is_file() else Path(resolve_checkpoint(checkpoint))


def tensor_states(path, steps=(1, 16)):
    with np.load(path) as data:
        if str(data["latent_timing"]) != "post" or not np.array_equal(data["outer_step_numbers"], np.arange(1, 17)):
            raise ValueError(f"Expected corrected steps 1..16: {path}")
        labels = data["raw_accuracies"].max(axis=1).astype(np.int64)
        low = data["raw_latents_L"]
        high = data["raw_latents_H"]
        features = {}
        for step in steps:
            indices = np.flatnonzero(data["outer_step_numbers"] == step)
            if len(indices) != 1:
                raise ValueError(f"Outer step {step} is not available in {path}")
            index = int(indices[0])
            features[f"outer_step{step}"] = np.concatenate([low[:, index], high[:, index]], axis=1).astype(np.float32)
    return features, labels


def prepare_features(root, task, output, cache_features=False):
    folder_name, train_name, test_name = TASKS[task]
    folder = root / "data" / folder_name
    task_output = output / task
    task_output.mkdir(parents=True, exist_ok=True)
    cache = task_output / "features.npz"
    metadata_path = task_output / "feature_metadata.json"
    source_paths = [folder / "probe_train_latents_post.npz", folder / "probe_test_latents_post.npz",
                    folder / "probe_test_balanced_indices.npy"]
    source_paths += [folder / split / name for split in (train_name, test_name)
                     for name in ("all__inputs.npy", "all__puzzle_indices.npy", "all__puzzle_identifiers.npy", "all__group_indices.npy")]
    source_paths.append(folder / "identifiers.json")
    model_path = checkpoint_path(root, task)
    source_paths.append(model_path)
    identities = [{"path": str(path), "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns} for path in source_paths]
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["sources"] != identities:
            raise ValueError("A baseline source changed; use a new output directory")
    if cache_features and cache.exists() and metadata_path.exists():
        print(f"Reusing cached {task} features", flush=True)
        with np.load(cache) as saved:
            arrays = {key: saved[key] for key in saved.files}
        return arrays, metadata
    state = strip_checkpoint_prefixes(torch.load(model_path, map_location="cpu", weights_only=True, mmap=True))
    arrays, diagnostic, names_by_split = {}, {}, {}
    all_initial = []
    for split, name, latent_name in (("train", train_name, "train"), ("test", test_name, "test")):
        data_dir = folder / name
        inputs = np.load(data_dir / "all__inputs.npy")
        ids = example_puzzle_ids(data_dir, len(inputs))
        print(f"  {task} {split}: {len(inputs)} examples; extracting static features...", flush=True)
        embeddings, initial, error = frozen_embedding_features(inputs, ids, state)
        views, labels = tensor_states(folder / f"probe_{latent_name}_latents_post.npz")
        if len(labels) != len(inputs):
            raise ValueError("Inputs and saved latent labels have different row counts")
        views.update(embeddings)
        features, names = difficulty_features(task, inputs)
        views["difficulty_features"] = features
        scalar = "area" if task == "arc" else "clue_count"
        views["difficulty_scalar"] = features[:, [names.index(scalar)]]
        views["input_tokens"] = inputs
        arrays.update({f"{split}__{key}": value for key, value in views.items()})
        arrays[f"{split}__labels"] = labels
        arrays[f"{split}__groups"] = load_task_ids(str(data_dir), len(labels))
        diagnostic[split] = {"encoder_mean_max_error": error, "unique_puzzle_ids": int(len(np.unique(ids))),
                             "puzzle_embedding_max_feature_std": float(embeddings["puzzle_embedding_mean"].astype(np.float64).std(axis=0).max())}
        names_by_split[split] = names
        all_initial.append(initial)
    if names_by_split["train"] != names_by_split["test"] or not np.array_equal(all_initial[0], all_initial[1]):
        raise ValueError("Inconsistent train/test feature definitions")
    arrays["reset_state"] = all_initial[0]
    arrays["balanced_indices"] = np.load(folder / "probe_test_balanced_indices.npy")
    if task == "arc":
        if np.intersect1d(arrays["train__groups"], arrays["test__groups"]).size:
            raise ValueError("ARC base tasks overlap between training and test")
    else:
        left, right = [np.ascontiguousarray(arrays[f"{split}__input_tokens"]) for split in ("train", "test")]
        dtype = np.dtype((np.void, left.dtype.itemsize * left.shape[1]))
        if np.intersect1d(left.view(dtype), right.view(dtype)).size:
            raise ValueError("Sudoku input puzzles overlap between training and test")
    selected = arrays["balanced_indices"]
    balanced_labels = arrays["test__labels"][selected]
    with np.load(folder / "probe_test_balanced_latents_post.npz") as saved:
        if not np.array_equal(balanced_labels, saved["raw_accuracies"].max(axis=1).astype(np.int64)):
            raise ValueError("Balanced test membership differs from the historical split")
    if int(balanced_labels.sum()) * 2 != len(selected):
        raise ValueError("Historical balanced test is not balanced")
    metadata = {"sources": identities, "checkpoint": str(model_path), "puzzle_prefix_length": 16,
                "feature_names": names_by_split["train"], "difficulty_scalar": "area" if task == "arc" else "clue_count",
                "vocab_size": int(state["inner.embed_tokens.embedding_weight"].shape[0]),
                "diagnostics": diagnostic, "train_test_overlap": 0,
                "feature_shapes": {key: list(value.shape) for key, value in arrays.items()},
                "no_solution_arrays_read": True}
    if cache_features:
        np.savez_compressed(cache, **arrays)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return arrays, metadata


def evaluate(labels, logits, threshold):
    return metric_values(labels, logits, threshold)


def train_group(names, train_views, test_views, labels, train_idx, val_idx, seed, args, device, vocab_size, return_state_dict=False):
    token_view = names == ["input_onehot"]
    constant_views = [] if token_view else [
        np.array_equal(train, np.broadcast_to(train[0], train.shape))
        and np.array_equal(test, np.broadcast_to(train[0], test.shape))
        for train, test in zip(train_views, test_views)
    ]
    if token_view:
        train_tensor = torch.from_numpy(train_views[0]).to(device=device, dtype=torch.long)
        test_tensor = torch.from_numpy(test_views[0]).to(device=device, dtype=torch.long)
        dimension = train_tensor.shape[1] * vocab_size
    else:
        train_tensor = torch.from_numpy(np.stack(train_views)).to(device)
        test_tensor = torch.from_numpy(np.stack(test_views)).to(device)
        dimension = train_tensor.shape[-1]
    def batch_features(tensor, indices):
        if token_view:
            tokens = tensor.index_select(0, indices)
            return F.one_hot(tokens, num_classes=vocab_size).flatten(1).float().unsqueeze(0)
        return tensor.index_select(1, indices)
    def inference(model, tensor, indices):
        model.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(indices), args.eval_batch_size):
                chunks.append(model(batch_features(tensor, indices[start:start + args.eval_batch_size])).float().cpu().numpy())
        logits = np.concatenate(chunks, axis=1)
        # One unique input has one score; batch-size roundoff must not rank it.
        for index, constant in enumerate(constant_views):
            if constant:
                logits[index].fill(logits[index, 0])
        return logits
    model = VectorizedMLP112(len(names), dimension, seed=seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    y = torch.tensor(labels, dtype=torch.float32, device=device)
    train_gpu = torch.tensor(train_idx, device=device)
    val_gpu = torch.tensor(val_idx, device=device)
    pos = int(labels[train_idx].sum())
    weight = torch.tensor((len(train_idx) - pos) / pos, device=device)
    best_acc = np.full(len(names), -1.0)
    best_epoch = np.zeros(len(names), dtype=int)
    best = {key: value.detach().clone() for key, value in model.state_dict().items()}
    histories = {name: [] for name in names}
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        generator = torch.Generator().manual_seed(seed * 1000 + epoch)
        order = torch.randperm(len(train_idx), generator=generator).to(device)
        indices = train_gpu.index_select(0, order)
        total = torch.zeros(len(names), device=device)
        batches = 0
        for start in range(0, len(train_idx), args.batch_size):
            batch_idx = indices[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(batch_features(train_tensor, batch_idx))
                target = y.index_select(0, batch_idx).unsqueeze(0).expand_as(logits)
                losses = F.binary_cross_entropy_with_logits(logits, target, pos_weight=weight, reduction="none").mean(dim=1)
            losses.sum().backward()
            clip_per_model_grad_norm(model, 1.0)
            optimizer.step()
            total += losses.detach()
            batches += 1
        val_logits = inference(model, train_tensor, val_gpu)
        accuracy = np.mean((val_logits >= 0) == labels[val_idx][None, :], axis=1)
        improved = accuracy > best_acc
        if improved.any():
            best_acc[improved] = accuracy[improved]
            best_epoch[improved] = epoch
            for key, value in model.state_dict().items():
                best[key][improved] = value.detach()[improved]
        for index, name in enumerate(names):
            histories[name].append({"epoch": epoch, "train_weighted_bce": float(total[index].item()/batches),
                                    "validation_accuracy": float(accuracy[index])})
        if epoch == 1 or epoch % 5 == 0:
            print(f"    epoch {epoch:02}/{args.epochs} | val accuracy " + ", ".join(f"{name}={accuracy[i]:.4f}" for i,name in enumerate(names)), flush=True)
    model.load_state_dict(best)
    val_logits = inference(model, train_tensor, val_gpu)
    test_logits = inference(model, test_tensor, torch.arange(test_tensor.shape[0] if token_view else test_tensor.shape[1], device=device))
    result = {}
    for index, name in enumerate(names):
        threshold = validation_threshold(labels[val_idx], val_logits[index])
        result[name] = {"logits": test_logits[index], "threshold": threshold, "best_epoch": int(best_epoch[index]),
                        "best_validation_accuracy": float(best_acc[index]), "history": histories[name],
                        "input_dim": dimension, "parameters": dimension * 112 + 225,
                        "group_training_seconds": time.perf_counter() - started}
        if return_state_dict:
            result[name]["state_dict"] = {
                key: value[index:index + 1].detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    del model, optimizer, train_tensor, test_tensor
    gc.collect()
    return result


def canonicalize_saved_constant_puzzle_scores(output, args):
    task_dir = output / "sudoku"
    metadata_path = task_dir / "feature_metadata.json"
    if "sudoku" not in args.tasks or not metadata_path.exists():
        return
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if any(metadata["diagnostics"][split]["puzzle_embedding_max_feature_std"] != 0
           or metadata["diagnostics"][split]["unique_puzzle_ids"] != 1 for split in ("train", "test")):
        return
    # In this Sudoku dataset every input uses checkpoint puzzle identifier zero.
    balanced_source = next(source["path"] for source in metadata["sources"]
                           if Path(source["path"]).name == "probe_test_balanced_indices.npy")
    balanced = np.load(balanced_source)
    for seed in args.seeds:
        folder = task_dir / f"seed_{seed}"
        path = folder / "puzzle_embedding_mean.json"
        prediction_path = folder / "puzzle_embedding_mean_predictions.npz"
        if not path.exists() or not prediction_path.exists():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if "constant_input_score_canonicalization" in record:
            continue
        with np.load(prediction_path) as saved:
            logits, labels = saved["logits"], saved["labels"]
        corrected = np.full_like(logits, logits[0])
        discrepancy = float(np.max(np.abs(corrected - logits)))
        if discrepancy > 5e-5:
            raise ValueError("Constant-input scores differ by more than floating-point roundoff")
        record["constant_input_score_canonicalization"] = {
            "max_abs_roundoff": discrepancy, "raw_balanced_auroc": record["metrics"]["balanced"]["auroc"],
            "method": "repeat the score of the single unique input; raw batch logits retained",
        }
        for split, indices in (("balanced", balanced), ("full", np.arange(len(labels)))):
            record["metrics"][split] = {"n_examples": len(indices), "n_positives": int(labels[indices].sum()),
                                         **evaluate(labels[indices], corrected[indices], record["threshold"])}
        np.savez_compressed(prediction_path, logits=corrected, labels=labels, raw_batch_logits=logits)
        path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def summarize(output, args):
    canonicalize_saved_constant_puzzle_scores(output, args)
    records = [json.loads(path.read_text(encoding="utf-8")) for task in args.tasks
               for seed in args.seeds for path in (output / task / f"seed_{seed}").glob("*.json")]
    rows = [{**{k: r[k] for k in ("dataset", "seed", "baseline", "model", "input_dim", "parameters", "best_epoch", "best_validation_accuracy")},
             "test_split": split, **values} for r in records for split, values in r["metrics"].items()]
    if not rows:
        return
    write_csv(output / "per_seed_results.csv", rows)
    aggregates = []
    for task in args.tasks:
        for baseline in LABELS:
            for split in ("balanced", "full"):
                selected = [r for r in rows if r["dataset"] == task and r["baseline"] == baseline and r["test_split"] == split]
                if not selected:
                    continue
                aggregate = {"dataset": task, "baseline": baseline, "label": LABELS[baseline], "test_split": split,
                             "num_seeds": len(selected), "input_dim": selected[0]["input_dim"], "parameters": selected[0]["parameters"]}
                for metric in REPORT_METRICS:
                    values = np.asarray([r[metric] for r in selected])
                    aggregate[f"{metric}_mean"] = float(values.mean())
                    aggregate[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
                aggregates.append(aggregate)
    write_csv(output / "aggregate_results.csv", aggregates)
    lines = ["# Input and Difficulty Solvability Baselines", "",
             "All baselines predict exact correctness at ANY of the 16 frozen-TRM outer steps. "
             "The same existing unbalanced training pool, grouped 90/10 train/validation splits and "
             "historical balanced held-out test membership are used. Full held-out results are also saved. "
             "Only input grids, frozen checkpoint input embeddings, and reset-state buffers enter the static baseline features. "
             "Solution grids, future predictions and trajectory statistics do not enter those features.", "",
             "## Features and Training", "",
             "- Input one-hot preserves spatial position and all input token IDs, including padding/EOS; it excludes puzzle IDs.",
             "- Token-embedding mean is the frozen TRM input token embedding averaged over grid/padding positions, without puzzle-prefix tokens.",
             "- Puzzle-embedding mean pools the frozen puzzle prefix only (16 positions, of which 15 are zero-padded at input). "
             "Sudoku uses the same puzzle identifier for every example, making this representation constant. "
             "Identical inputs use one repeated score to prevent batch-size floating-point roundoff from creating artificial rankings; "
             "any corrected cached batch logits are retained in the prediction NPZ and recorded in the result JSON.",
             "- Pre-recursion input mean is exactly the frozen TRM input encoding pooled over grid and puzzle-prefix positions, "
             "before any recurrent block. Extraction is checked against `_input_embeddings` directly.",
             "- Reset zL/zH are input-independent constant initialization buffers. Their best constant weighted-BCE prediction is 0.5; "
             "we report that analytical no-information baseline rather than optimizing an input-independent network.",
             "- ARC difficulty descriptors use dimensions, color frequencies/entropy, symmetries and four-connected same-color foreground components. "
             "The scalar baseline uses area. Background for object statistics is the most frequent input color.",
             "- Sudoku descriptors use clue counts, row/column/box clue distributions, digit frequencies and legal candidate counts "
             "computed from givens only. Candidates are not propagated and no Sudoku solver is run. The scalar baseline uses clue count.",
             "- Difficulty descriptors are standardized using each training fold only. Frozen embeddings and recursive states retain the existing raw scale.",
             "- MLP baselines use Linear(input_dim,112) -> ReLU -> Linear(112,1), no normalization/dropout. "
             f"They train for {args.epochs} epochs, AdamW lr={args.lr:g}, weight_decay={args.weight_decay:g}, "
             f"batch size {args.batch_size}, weighted BCE, gradient clipping 1 and CUDA bfloat16 autocast. "
             "Checkpoint selection is highest validation accuracy at 0.5, first epoch winning ties. "
             "All MLP feature conditions share each seed's split and minibatch example order. References are retrained under this same runner.",
             "- Simple difficulty logistic baselines use StandardScaler -> sklearn LogisticRegression(C=1, class_weight=balanced, max_iter=1000), "
             "fitted on training rows only. They are separate statistical baselines, not changes to the existing probe optimizer.", "",
             "## Balanced Held-Out Results", "",
             "Mean +/- sample standard deviation across seeds. Full precision is retained in the CSV.", "",
             "| Dataset | Baseline | Seeds | AUROC | Accuracy at 0.5 |",
             "| --- | --- | ---: | ---: | ---: |"]
    for row in aggregates:
        if row["test_split"] == "balanced":
            sd = row["auroc_std"]
            acc_sd = row["accuracy_at_0_5_std"]
            lines.append(f"| {row['dataset']} | {row['label']} | {row['num_seeds']} | {row['auroc_mean']:.4f}" +
                         (f" +/- {sd:.4f}" if sd is not None else "") + f" | {100*row['accuracy_at_0_5_mean']:.2f}%" +
                         (f" +/- {100*acc_sd:.2f} pp" if acc_sd is not None else "") + " |")
    lines += ["", "## Interpretation and Reproducibility", "",
              "These controls assess static predictive information and task-embedding confounds. "
              "Prefix positions in post-recursion states have themselves been updated by reasoning, so they are not simply the frozen input puzzle embeddings. "
              "This experiment does not ablate those positions inside TRM or remove their influence on grid states. "
              "Numeric puzzle-ID values are never used as ordered numeric features. ARC train/validation/test grouping uses base tasks. "
              "Seed variability is not a confidence interval over independent ARC tasks.", "",
              "Feature metadata records checkpoint/source identities, input row alignment and encoder checks. "
              "Per-seed directories store split indices, training histories and test logits. Existing probe and latent artifacts are untouched.", "",
              "```powershell", r".\venv\Scripts\python.exe -u scripts\run_input_difficulty_baselines.py", "```", ""]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    for task in args.tasks:
        selected = [r for r in aggregates if r["dataset"] == task and r["test_split"] == "balanced"]
        if not selected:
            continue
        fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
        positions = np.arange(len(selected))
        means = [r["auroc_mean"] for r in selected]
        errors = [r["auroc_std"] or 0 for r in selected]
        ax.barh(positions, means, xerr=errors, color=["#55a868" if r["baseline"].startswith("outer_") else "#3274a1" for r in selected], capsize=3)
        ax.set_yticks(positions, [r["label"] for r in selected])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.03)
        ax.axvline(0.5, linestyle="--", color="0.4", linewidth=1)
        ax.set_xlabel("Held-out AUROC (mean +/- seed standard deviation)")
        ax.set_title(f"{task.upper()}: input, difficulty and recursive-state baselines")
        ax.grid(axis="x", alpha=0.2)
        fig.savefig(output / f"{task}_baselines.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1337, 1338, 1339])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--output-dir", default="runs/input_difficulty_baselines_mlp112")
    parser.add_argument("--cache-features", action="store_true", help="Optionally save large feature arrays for faster resumes")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.self_test:
        self_test()
        return
    if min(args.epochs, args.batch_size, args.eval_batch_size) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Counts must be positive and seeds unique")
    root = Path.cwd()
    output = root / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        saved_config = json.loads((output / "config.json").read_text(encoding="utf-8"))
        for key, value in saved_config.items():
            setattr(args, key, value)
        summarize(output, args)
        return
    config = {k: v for k,v in vars(args).items() if k not in ("self_test", "summarize_only", "output_dir")}
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Existing run has different settings; choose another output directory")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; static/input MLP-112 baselines; no TRM trajectory inference", flush=True)
    for task in args.tasks:
        arrays, metadata = prepare_features(root, task, output, args.cache_features)
        labels, test_labels = arrays["train__labels"], arrays["test__labels"]
        balanced = arrays["balanced_indices"]
        all_test = np.arange(len(test_labels))
        feature_sets = (
            ["input_onehot"],
            ["token_embedding_mean", "puzzle_embedding_mean", "pre_recursion_input_mean"],
            ["outer_step1", "outer_step16"],
            ["difficulty_features_mlp"],
        )
        for seed in args.seeds:
            seed_dir = output / task / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
            train_idx, val_idx = next(splitter.split(np.arange(len(labels)), labels, groups=arrays["train__groups"]))
            if np.intersect1d(arrays["train__groups"][train_idx], arrays["train__groups"][val_idx]).size:
                raise ValueError("Train/validation groups overlap")
            split_hash = hashlib.sha256(train_idx.tobytes() + val_idx.tobytes()).hexdigest()
            np.savez(seed_dir / "split_indices.npz", train_idx=train_idx, val_idx=val_idx)
            def save_result(name, result, model_name):
                logits = result.pop("logits")
                history = result.pop("history", None)
                record = {"dataset": task, "seed": seed, "baseline": name, "model": model_name,
                          "split_sha256": split_hash, **result,
                          "metrics": {split: {"n_examples": len(indices), "n_positives": int(test_labels[indices].sum()),
                                               **evaluate(test_labels[indices], logits[indices], result["threshold"])}
                                      for split,indices in (("balanced",balanced),("full",all_test))}}
                if history is not None:
                    write_csv(seed_dir / f"{name}_history.csv", history)
                np.savez_compressed(seed_dir / f"{name}_predictions.npz", logits=logits, labels=test_labels)
                (seed_dir / f"{name}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                print(f"  {task}/{seed}/{name}: AUROC={record['metrics']['balanced']['auroc']:.4f} "
                      f"acc={record['metrics']['balanced']['accuracy_at_0_5']:.4f}", flush=True)
            for baseline in ("train_prior", "reset_state_constant"):
                if (seed_dir / f"{baseline}.json").exists():
                    continue
                probability = float(labels[train_idx].mean()) if baseline == "train_prior" else 0.5
                logit = float(np.log(probability/(1-probability)))
                save_result(baseline, {"logits": np.full(len(test_labels),logit), "threshold": 0.5,
                                      "input_dim": 0 if baseline == "train_prior" else 1024, "parameters": 1,
                                      "best_epoch": None, "best_validation_accuracy": None}, "constant")
            for baseline, view in (("difficulty_scalar_logistic", "difficulty_scalar"), ("difficulty_features_logistic", "difficulty_features")):
                if (seed_dir / f"{baseline}.json").exists():
                    continue
                x = arrays[f"train__{view}"]
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=seed))
                model.fit(x[train_idx], labels[train_idx])
                threshold = validation_threshold(labels[val_idx], model.decision_function(x[val_idx]))
                save_result(baseline, {"logits": model.decision_function(arrays[f"test__{view}"]), "threshold": threshold,
                                      "input_dim": x.shape[1], "parameters": x.shape[1]+1, "best_epoch": None,
                                      "best_validation_accuracy": float(np.mean((model.decision_function(x[val_idx])>=0)==labels[val_idx]))}, "sklearn_logistic")
            for names in feature_sets:
                pending = [name for name in names if not (seed_dir / f"{name}.json").exists()]
                if not pending:
                    continue
                print(f"\n{task.upper()} seed {seed}: {', '.join(pending)}", flush=True)
                train_views, test_views = [], []
                for name in pending:
                    key = "input_tokens" if name == "input_onehot" else "difficulty_features" if name == "difficulty_features_mlp" else name
                    train, test = arrays[f"train__{key}"], arrays[f"test__{key}"]
                    if name == "difficulty_features_mlp":
                        scaler = StandardScaler().fit(train[train_idx])
                        train, test = scaler.transform(train).astype(np.float32), scaler.transform(test).astype(np.float32)
                        np.savez(seed_dir / "difficulty_scaler.npz", mean=scaler.mean_, scale=scaler.scale_)
                    train_views.append(train)
                    test_views.append(test)
                results = train_group(pending, train_views, test_views, labels, train_idx, val_idx, seed, args, device, metadata["vocab_size"])
                for name in pending:
                    save_result(name, results[name], "mlp112_relu")
                summarize(output, args)
            summarize(output, args)
        del arrays
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summarize(output,args)
    print(f"Completed baselines: {output}", flush=True)


if __name__ == "__main__":
    main()
