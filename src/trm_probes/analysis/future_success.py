"""E2: first success, future success, and frozen TRM halting-head baselines."""

import argparse
import csv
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
from sklearn.metrics import average_precision_score, precision_recall_curve, auc, roc_auc_score

from trm_probes.data.collect_outer import build_config, read_metadata, strip_checkpoint_prefixes
from trm_probes.analysis.input_features import example_puzzle_ids
from trm_probes.analysis.decoded_baselines import decode_head, verify_checkpoint
from trm_probes.analysis.input_baselines import TASKS, checkpoint_path, tensor_states, train_group
from trm_probes.analysis.inference import atomic_json, identity, model_config, move_carry
from trm_probes.analysis.metrics import metric_values
from trm_probes.data.groups import load_task_ids


STEPS = (1, 2, 4, 8)
METRICS = ("auroc", "auprc", "pr_auc_trapezoid", "accuracy_at_0_5", "bce_bits_per_example")


def future_cohort(correct, step):
    """Columns are actual post-update steps 1..16, indexed by t-1."""
    return ~correct[:, :step].any(axis=1), correct[:, step:].any(axis=1).astype(np.int64)


def first_success(correct):
    solved = correct.any(axis=1)
    return np.bincount(correct[solved].argmax(axis=1), minlength=correct.shape[1])


def read_correct(path):
    with np.load(path) as data:
        if (str(data["latent_timing"]) != "post" or str(data["pooling"]) != "mean"
                or not np.array_equal(data["outer_step_numbers"], np.arange(1, 17))):
            raise ValueError(f"Expected mean-pooled actual post-update steps 1..16: {path}")
        correct = data["raw_accuracies"]
    if correct.ndim != 2 or correct.shape[1] != 16 or not np.isin(correct, [0, 1]).all():
        raise ValueError(f"Invalid binary per-step correctness: {path}")
    return correct.astype(bool)


def split_indices(root, task, seed, args):
    with np.load(root / args.baseline_dir / task / f"seed_{seed}" / "split_indices.npz") as saved:
        return saved["train_idx"], saved["val_idx"]


def make_preflight(root, output, args):
    result = {}
    for task in args.tasks:
        folder_name, train_name, test_name = TASKS[task]
        folder = root / "data" / folder_name
        train, test = [read_correct(folder / f"probe_{split}_latents_post.npz") for split in ("train", "test")]
        balanced = np.load(folder / "probe_test_balanced_indices.npy")
        if (len(np.unique(balanced)) != len(balanced) or balanced.min() < 0 or balanced.max() >= len(test)
                or test[balanced].any(axis=1).sum() * 2 != len(balanced)):
            raise ValueError("Invalid historical balanced test membership")
        if not np.array_equal(test[balanced], read_correct(folder / "probe_test_balanced_latents_post.npz")):
            raise ValueError("Historical balanced test accuracy rows differ")
        groups = load_task_ids(str(folder / train_name), len(train))
        test_groups = load_task_ids(str(folder / test_name), len(test))
        if task == "arc" and np.intersect1d(groups, test_groups).size:
            raise ValueError("ARC base tasks cross training/test boundaries")
        if task == "sudoku":
            grids = [np.ascontiguousarray(np.load(folder / name / "all__inputs.npy"))
                     for name in (train_name, test_name)]
            row_type = np.dtype((np.void, grids[0].dtype.itemsize * grids[0].shape[1]))
            if np.intersect1d(grids[0].view(row_type), grids[1].view(row_type)).size:
                raise ValueError("Sudoku input puzzles cross training/test boundaries")
        report = {"histograms": {}, "future": {}, "folds": {}, "any_balanced_test_n": len(balanced)}
        for name, correct in (("train", train), ("test", test)):
            counts = first_success(correct)
            report["histograms"][name] = {
                "n": len(correct), "ever_solved": int(counts.sum()), "counts": counts.tolist(),
                "fraction_first_solved_at_1_among_solved": float(counts[0] / counts.sum()),
                "fraction_of_all_examples_solved_at_1": float(counts[0] / len(correct)),
            }
        for step in STEPS:
            eligible, labels = future_cohort(test, step)
            report["future"][str(step)] = {"test_n": int(eligible.sum()), "test_positive": int(labels[eligible].sum()),
                                            "test_groups": int(len(np.unique(test_groups[eligible]))),
                                            "test_positive_groups": int(len(np.unique(test_groups[eligible & (labels == 1)]))),
                                            "skip": int(labels[eligible].sum()) < args.min_test_positives}
        for seed in args.seeds:
            tr, va = split_indices(root, task, seed, args)
            if (not np.array_equal(np.sort(np.concatenate([tr, va])), np.arange(len(train)))
                    or np.intersect1d(groups[tr], groups[va]).size):
                raise ValueError("Archived train/validation split is not isolated and exhaustive")
            fold = {"sha256": hashlib.sha256(tr.tobytes() + va.tobytes()).hexdigest(), "future": {}}
            for step in STEPS:
                eligible, labels = future_cohort(train, step)
                selected = [idx[eligible[idx]] for idx in (tr, va)]
                fold["future"][str(step)] = {f"{name}_{key}": value
                    for name, indices in zip(("train", "validation"), selected)
                    for key, value in (("n", len(indices)), ("positive", int(labels[indices].sum())))}
            report["folds"][str(seed)] = fold
        result[task] = report
        print(f"\n{task.upper()}: first solved at 1 / ever solved = "
              f"{report['histograms']['test']['counts'][0]}/{report['histograms']['test']['ever_solved']} "
              f"({report['histograms']['test']['fraction_first_solved_at_1_among_solved']:.2%})", flush=True)
        for step, counts in report["future"].items():
            print(f"  t={step}: test n={counts['test_n']}, positives={counts['test_positive']}"
                  + (" -> SKIP" if counts["skip"] else ""), flush=True)
    atomic_json(output / "preflight.json", result)
    return result


def score_metrics(labels, logits, threshold=0.5):
    values = metric_values(labels, logits, threshold)
    # AP is the repository's usual PR-AUC. Also expose the trapezoidal definition.
    precision, recall, _ = precision_recall_curve(labels, logits)
    values["auprc"] = float(average_precision_score(labels, logits))
    values["pr_auc_trapezoid"] = float(auc(recall, precision))
    return values


def run_probes(root, output, preflight, args, device):
    for task in args.tasks:
        folder = root / "data" / TASKS[task][0]
        train_correct, test_correct = [read_correct(folder / f"probe_{split}_latents_post.npz")
                                       for split in ("train", "test")]
        train_features, _ = tensor_states(folder / "probe_train_latents_post.npz", steps=(*STEPS, 16))
        test_features, _ = tensor_states(folder / "probe_test_latents_post.npz", steps=(*STEPS, 16))
        conditions = []
        for step in STEPS:
            eligible, labels = future_cohort(train_correct, step)
            test_eligible, test_labels = future_cohort(test_correct, step)
            if not preflight[task]["future"][str(step)]["skip"]:
                conditions.append(("future_success", step, eligible, labels,
                                   np.flatnonzero(test_eligible), test_labels))
        if not args.no_final:
            labels, test_labels = train_correct[:, -1].astype(np.int64), test_correct[:, -1].astype(np.int64)
            rng = np.random.default_rng(42)
            members = [np.flatnonzero(test_labels == value) for value in (0, 1)]
            take = min(map(len, members))
            selected = np.sort(np.concatenate([rng.choice(indices, take, replace=False) for indices in members]))
            np.save(output / task / "final_label_balanced_test_indices.npy", selected)
            for step in (1, 16):
                conditions.append(("final_success", step, np.ones(len(labels), dtype=bool), labels, selected, test_labels))
        for seed in args.seeds:
            original_train, original_val = split_indices(root, task, seed, args)
            seed_dir = output / task / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            for target, step, eligible, labels, selected, all_test_labels in conditions:
                name = f"{target}_step{step}"
                path = seed_dir / f"{name}.json"
                if path.exists():
                    print(f"Reusing {task} seed {seed} {name}", flush=True)
                    continue
                train_idx, val_idx = [idx[eligible[idx]] for idx in (original_train, original_val)]
                if any(len(np.unique(labels[indices])) != 2 for indices in (train_idx, val_idx)):
                    raise ValueError(f"{task} {seed} {name}: a filtered train/validation fold has only one class")
                print(f"\nTrain {task} seed {seed} {name}: train={len(train_idx)}, val={len(val_idx)}, "
                      f"test={len(selected)} ({all_test_labels[selected].sum()} positive)", flush=True)
                features = f"outer_step{step}"
                result = train_group([name], [train_features[features]], [test_features[features][selected]],
                                     labels, train_idx, val_idx, seed, args, device, vocab_size=0,
                                     return_state_dict=True)[name]
                logits, state = result.pop("logits"), result.pop("state_dict")
                torch.save(state, seed_dir / f"{name}.pt")
                reload_error = verify_checkpoint(state, test_features[features][selected], logits, False, 0,
                                                 args.eval_batch_size, device)
                np.savez_compressed(seed_dir / f"{name}_predictions.npz", logits=logits,
                                    labels=all_test_labels[selected], source_indices=selected,
                                    train_indices=train_idx, validation_indices=val_idx)
                record = {"dataset": task, "condition": target, "method": "MLP-112", "step": step, "seed": seed,
                          "row_type": "probe_seed", "test_n": len(selected),
                          "test_positive": int(all_test_labels[selected].sum()),
                          "split_sha256": preflight[task]["folds"][str(seed)]["sha256"],
                          "train_n": len(train_idx), "train_positive": int(labels[train_idx].sum()),
                          "validation_n": len(val_idx), "validation_positive": int(labels[val_idx].sum()),
                          "checkpoint_reload_max_error": reload_error, **result,
                          "metrics": score_metrics(all_test_labels[selected], logits, result["threshold"])}
                atomic_json(path, record)
                print(f"  AUROC={record['metrics']['auroc']:.4f}, AP={record['metrics']['auprc']:.4f}", flush=True)
        del train_features, test_features
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def collect_q(root, task, output, args, device):
    from trm.models.architectures.trm import TinyRecursiveReasoningModel_ACTV1

    folder_name, _, test_name = TASKS[task]
    folder, cache = root / "data" / folder_name, output / task / "q_head"
    cache.mkdir(parents=True, exist_ok=True)
    data_dir = folder / test_name
    inputs = np.load(data_dir / "all__inputs.npy", mmap_mode="r")
    solutions = np.load(data_dir / "all__labels.npy", mmap_mode="r")
    puzzle_ids = example_puzzle_ids(data_dir, len(inputs))
    source = folder / "probe_test_latents_post.npz"
    correct = read_correct(source)
    balanced = np.load(folder / "probe_test_balanced_indices.npy")
    depth = np.zeros(len(correct), dtype=np.int64)
    depth[balanced] = 16
    for step in STEPS:
        eligible, labels = future_cohort(correct, step)
        if labels[eligible].sum() >= args.min_test_positives:
            depth[eligible] = np.maximum(depth[eligible], step)
    phases = {int(value): np.flatnonzero(depth == value) for value in np.unique(depth) if value}
    required_rows = int(np.count_nonzero(depth))
    checkpoint = checkpoint_path(root, task)
    batch_size = args.arc_inference_batch_size if task == "arc" else args.sudoku_inference_batch_size
    if batch_size % 8:
        raise ValueError("Inference batch sizes must be multiples of historical batch size 8")
    config_args = model_config(batch_size)
    config_args.task = task
    config = build_config(config_args, read_metadata(str(data_dir)))
    sources = [source, checkpoint, folder / "probe_test_balanced_indices.npy"] + [data_dir / name for name in
        ("all__inputs.npy", "all__labels.npy", "all__puzzle_indices.npy", "all__puzzle_identifiers.npy")]
    signature = {"sources": [identity(path) for path in sources], "config": config,
                 "q_score": "q_head(post_update_zH[:,0])[:,0]", "head_batch_size": 8,
                 "coverage": "balanced_test_all_16_steps_plus_eligible_future_steps",
                 "min_test_positives": args.min_test_positives,
                 "inference_amp": "bfloat16" if device.type == "cuda" else "disabled"}
    manifest_path, values_path = cache / "manifest.json", cache / "halt_logits.npy"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if signature != manifest["signature"]:
            raise ValueError("Q-head sources/settings changed; use a new output directory")
    else:
        if values_path.exists():
            raise ValueError("Untracked Q-head cache")
        values = np.lib.format.open_memmap(values_path, mode="w+", dtype=np.float32, shape=correct.shape)
        values[:] = np.nan
        values.flush()
        del values
        manifest = {"signature": signature, "processed": 0, "total": required_rows,
                    "native_test_n": len(inputs), "collection_seconds": 0.0,
                    "phases": {str(d): {"processed": 0, "total": len(indices)} for d, indices in phases.items()},
                    "pooled_max_abs_error": 0.0, "outcome_mismatches": 0, "historical_batch_fallbacks": 0}
        atomic_json(manifest_path, manifest)
        np.save(cache / "inference_depth.npy", depth)
    if manifest["processed"] == manifest["total"]:
        print(f"Reusing complete requested {task} Q-head scores ({required_rows} rows)", flush=True)
        return
    with np.load(source) as saved:
        reference_l, reference_h = saved["raw_latents_L"], saved["raw_latents_H"]
    model = TinyRecursiveReasoningModel_ACTV1(config).to(device).eval()
    state = strip_checkpoint_prefixes(torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True))
    model.load_state_dict(state, strict=True)
    del state
    values = np.lib.format.open_memmap(values_path, mode="r+")
    if values.shape != correct.shape or values.dtype != np.float32:
        raise ValueError("Q-head cache dimensions/precision differ")

    def infer(indices, num_steps):
        count = len(indices)
        # Preserve the native batch-8 core/head shape even for selected-row tails.
        if count % 8:
            indices = np.pad(indices, (0, 8 - count % 8), mode="edge")
        batch = {"inputs": torch.from_numpy(inputs[indices].astype(np.int64)).to(device),
                 "puzzle_identifiers": torch.from_numpy(puzzle_ids[indices].astype(np.int64)).to(device)}
        carry = move_carry(model.initial_carry(batch), device)
        scores, error, mismatches = [], 0.0, 0
        for step in range(num_steps):
            carry, _ = model(carry, batch)
            high, low = carry.inner_carry.z_H.float(), carry.inner_carry.z_L.float()
            predicted = decode_head(high, model.inner.lm_head.weight, device, 8)
            target = solutions[indices]
            observed = np.all((predicted == target) | (target == 0), axis=1) & (target != 0).any(axis=1)
            mismatches += int(np.count_nonzero(observed != correct[indices, step]))
            error = max(error, float(np.max(np.abs(low.mean(1).cpu().numpy().astype(np.float16).astype(np.float32)
                                                   - reference_l[indices, step].astype(np.float32)))),
                        float(np.max(np.abs(high.mean(1).cpu().numpy().astype(np.float16).astype(np.float32)
                                            - reference_h[indices, step].astype(np.float32)))))
            # This is the actual halting head, with historical BF16 GEMM shape.
            score = torch.cat([model.inner.q_head(high[start:start + 8, 0])[:, 0].float()
                               for start in range(0, len(indices), 8)])
            scores.append(score.cpu().numpy())
            carry.halted.fill_(False)
        return np.stack(scores, axis=1)[:count], error, mismatches

    started = time.perf_counter()
    for num_steps, members in phases.items():
        phase = manifest["phases"][str(num_steps)]
        initial = phase["processed"]
        print(f"Q-head {task}: {len(members)} rows require depth {num_steps}", flush=True)
        for start in range(initial, len(members), batch_size):
            end = min(start + batch_size, len(members))
            indices = members[start:end]
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                scores, error, mismatches = infer(indices, num_steps)
                if error > 0.002 or mismatches:
                    chunks = [infer(indices[offset:offset + 8], num_steps) for offset in range(0, len(indices), 8)]
                    scores = np.concatenate([chunk[0] for chunk in chunks])
                    error, mismatches = max(chunk[1] for chunk in chunks), sum(chunk[2] for chunk in chunks)
                    manifest["historical_batch_fallbacks"] += 1
                    print(f"  {task} depth {num_steps} rows {start}:{end}: batch-8 fallback; error={error}, mismatches={mismatches}", flush=True)
            if error > 0.002 or mismatches or not np.isfinite(scores).all():
                raise ValueError(f"{task} depth {num_steps} rows {start}:{end}: saved trajectory differs: error={error}, mismatches={mismatches}")
            values[np.ix_(indices, np.arange(num_steps))] = scores
            values.flush()
            manifest["processed"] += end - start
            phase["processed"] = end
            manifest["pooled_max_abs_error"] = max(manifest["pooled_max_abs_error"], error)
            manifest["outcome_mismatches"] += mismatches
            manifest["collection_seconds"] += time.perf_counter() - started
            started = time.perf_counter()
            atomic_json(manifest_path, manifest)
            if end == len(members) or (end - initial) % (batch_size * 5) == 0 or start == initial:
                print(f"Q-head {task} depth {num_steps}: {end}/{len(members)}; {manifest['collection_seconds']/60:.1f} min; "
                      f"pooled error={manifest['pooled_max_abs_error']:.6g}, mismatches={manifest['outcome_mismatches']}", flush=True)
    del model, values, reference_l, reference_h
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def flatten_record(record):
    return {**{key: value for key, value in record.items() if key not in ("metrics", "history")}, **record["metrics"]}


def summarize(output, preflight, args):
    rows = []
    for task in args.tasks:
        folder = Path.cwd() / "data" / TASKS[task][0]
        correct = read_correct(folder / "probe_test_latents_post.npz")
        for split, histogram in preflight[task]["histograms"].items():
            for step, count in enumerate(histogram["counts"], 1):
                rows.append({"dataset": task, "row_type": "first_success_histogram", "split": split,
                             "step": step, "count": count, "n": histogram["n"], "ever_solved": histogram["ever_solved"],
                             "fraction_among_solved": count / histogram["ever_solved"],
                             "fraction_among_all_examples": count / histogram["n"]})
        for step, info in preflight[task]["future"].items():
            train_correct = read_correct(folder / "probe_train_latents_post.npz")
            eligible, labels = future_cohort(train_correct, int(step))
            rows.append({"dataset": task, "row_type": "future_cohort", "condition": "future_success", "step": int(step),
                         "native_train_n": int(eligible.sum()), "native_train_positive": int(labels[eligible].sum()),
                         "test_n": info["test_n"], "test_positive": info["test_positive"],
                         "test_groups": info["test_groups"], "test_positive_groups": info["test_positive_groups"],
                         "test_positive_fraction": info["test_positive"] / info["test_n"]})
            if info["skip"]:
                rows.append({"dataset": task, "row_type": "skipped", "condition": "future_success", "step": int(step),
                             "test_n": info["test_n"], "test_positive": info["test_positive"],
                             "reason": f"fewer than {args.min_test_positives} test positives"})
        for seed in args.seeds:
            for path in sorted((output / task / f"seed_{seed}").glob("*.json")):
                rows.append(flatten_record(json.loads(path.read_text())))
        cache = output / task / "q_head"
        if (cache / "manifest.json").exists():
            manifest = json.loads((cache / "manifest.json").read_text())
            if manifest["processed"] == manifest["total"]:
                scores = np.load(cache / "halt_logits.npy")
                balanced = np.load(folder / "probe_test_balanced_indices.npy")
                if not np.isfinite(scores[balanced]).all():
                    raise ValueError("Non-finite Q scores")
                for step in range(1, 17):
                    labels = correct[balanced].any(axis=1).astype(np.int64)
                    rows.append({"dataset": task, "row_type": "q_head", "condition": "any_success_balanced",
                                 "method": "Q-head", "step": step, "test_n": len(balanced), "test_positive": int(labels.sum()),
                                 **score_metrics(labels, scores[balanced, step - 1])})
                for step in STEPS:
                    eligible, labels = future_cohort(correct, step)
                    if not preflight[task]["future"][str(step)]["skip"]:
                        if not np.isfinite(scores[eligible, step - 1]).all():
                            raise ValueError("Missing requested future-task Q scores")
                        rows.append({"dataset": task, "row_type": "q_head", "condition": "future_success", "method": "Q-head",
                                     "step": step, "test_n": int(eligible.sum()), "test_positive": int(labels[eligible].sum()),
                                     **score_metrics(labels[eligible], scores[eligible, step - 1])})
    aggregates = []
    keys = sorted({(r["dataset"], r["condition"], r["step"]) for r in rows if r["row_type"] == "probe_seed"})
    for task, condition, step in keys:
        selected = [r for r in rows if r["row_type"] == "probe_seed" and
                    (r["dataset"], r["condition"], r["step"]) == (task, condition, step)]
        aggregate = {"dataset": task, "condition": condition, "step": step, "row_type": "probe_mean_std",
                     "method": "MLP-112", "num_seeds": len(selected),
                     "test_n": selected[0]["test_n"], "test_positive": selected[0]["test_positive"]}
        for metric in METRICS:
            values = [r[metric] for r in selected]
            aggregate[metric] = float(np.mean(values))
            aggregate[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        aggregates.append(aggregate)
    rows.extend(aggregates)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "e2_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# E2: Future Success and Halting-Head Baselines", "",
             "Actual post-update outer steps 1..16; z_t = [mean(zL_t); mean(zH_t)] (1024 dimensions), "
             "including the existing puzzle-prefix tokens; no new scaling. Labels use saved masked exact correctness "
             "(ARC: non-padding targets; Sudoku: all 81 cells).", "",
             "Existing seed-specific grouped train/validation folds are filtered, never re-split. Native future-success "
             "test cohorts are not rebalanced. MLP: Linear(1024,112), ReLU, Linear(112,1); 20 epochs; batch 32; "
             "AdamW lr=1e-4, weight_decay=0.01; gradient clip 1; train-fold neg/pos loss weight; BF16 CUDA training, "
             "FP32 eval/no_grad; checkpoint by highest validation accuracy (first tie). Seeds: " + str(args.seeds) + ".", "",
             "Q-head scores have no fitting or sign selection: first head channel on post-update zH[:,0], "
             "trained by TRM for current-answer correctness, not eventual/future success. Test inference uses the "
             "original checkpoints and H=3, L=6, 16 steps, audited against every saved per-step outcome and pooled state. "
             "All 16 scores are extracted for the historical balanced test rows; other rows are inferred only as far "
             "as needed for their eligible future tasks. Unrequested cache entries may be NaN. "
             "Q-head is deterministic: no artificial seed standard deviation.", "",
             "PR-AUC means average precision (AP), as in prior probes; trapezoidal PR area is also in the CSV. "
             "AP's no-information baseline is the positive fraction in each cohort. AUROC chance is 0.5. "
             "Standard deviations are sample standard deviations across training seeds, not test confidence intervals.", "",
             "## First Success (Native Test)", "",
             "| Dataset | Ever solved | First solved at 1 | Fraction among solved | Fraction of all test examples |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for task in args.tasks:
        h = preflight[task]["histograms"]["test"]
        lines.append(f"| {task} | {h['ever_solved']} | {h['counts'][0]} | "
                     f"{h['fraction_first_solved_at_1_among_solved']:.2%} | {h['fraction_of_all_examples_solved_at_1']:.2%} |")
    lines += ["", "Counts for every step, for both train and test, are in `e2_results.csv`.", "",
              "## Native Future-Success Cohorts", "",
              "Training-pool counts below include both the archived training and validation folds; "
              "the CSV also reports their filtered counts separately for every seed.", "",
              "| Dataset | t | Train pool n | Train pool positive | Test n | Test positive | Positive test groups |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        if row["row_type"] == "future_cohort":
            lines.append(f"| {row['dataset']} | {row['step']} | {row['native_train_n']} | "
                         f"{row['native_train_positive']} | {row['test_n']} | {row['test_positive']} | "
                         f"{row['test_positive_groups']} |")
    lines += ["",
              "## Future Success (Unbalanced Native Test)", "",
              "| Dataset | t | Test n | Positive | MLP AUROC (mean +/- std) | MLP AP (mean +/- std) | Q AUROC | Q AP |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for task in args.tasks:
        for step in STEPS:
            info = preflight[task]["future"][str(step)]
            probe = next((r for r in aggregates if (r["dataset"], r["condition"], r["step"]) == (task, "future_success", step)), None)
            q = next((r for r in rows if r["row_type"] == "q_head" and
                      (r["dataset"], r["condition"], r["step"]) == (task, "future_success", step)), None)
            p_text = f"{probe['auroc']:.4f} +/- {probe['auroc_std']:.4f} | {probe['auprc']:.4f} +/- {probe['auprc_std']:.4f}" if probe else "skipped | skipped" if info["skip"] else "pending | pending"
            q_text = f"{q['auroc']:.4f} | {q['auprc']:.4f}" if q else "skipped | skipped" if info["skip"] else "pending | pending"
            lines.append(f"| {task} | {step} | {info['test_n']} | {info['test_positive']} | {p_text} | {q_text} |")
    lines += ["", "ARC t=4 and t=8 are omitted by the pre-specified <50-test-positive rule. "
              "ARC t=2 is retained but has only 132 positive test rows and 57-90 validation positives; "
              "augmentation rows are correlated within tasks, so seed SD is not sampling uncertainty.", "",
              "## Any-Step Q-Head AUROC (Historical Balanced Test)", "",
              "| Dataset | Outer step | n | Positive | AUROC | AP |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        if row.get("row_type") == "q_head" and row["condition"] == "any_success_balanced":
            lines.append(f"| {row['dataset']} | {row['step']} | {row['test_n']} | {row['test_positive']} | {row['auroc']:.4f} | {row['auprc']:.4f} |")
    if not args.no_final:
        lines += ["", "## Optional Final-Step Target", "",
                  "Uses the same native train/test pools and archived train/validation folds, but label=correct at step 16. "
                  "The test cohort is newly balanced for this label (seed 42); the historical ever-solved-balanced "
                  "membership is not necessarily balanced for final correctness. New indices are saved separately.", "",
                  "| Dataset | Input step | n | Positive | AUROC (mean +/- std) | AP (mean +/- std) |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in aggregates:
            if row["condition"] == "final_success":
                lines.append(f"| {row['dataset']} | {row['step']} | {row['test_n']} | {row['test_positive']} | "
                             f"{row['auroc']:.4f} +/- {row['auroc_std']:.4f} | {row['auprc']:.4f} +/- {row['auprc_std']:.4f} |")
    lines += ["", "## Reproduce or Resume", "", "```powershell",
              r".\venv\Scripts\python.exe scripts\run_e2_future_success.py", "```", "",
              "Completed fits and inference batches are reused after checking source/settings identities. "
              "Use `--stage summary` to regenerate the CSV, table, and figure without fitting or inference. "
              "Existing non-E2 results and source latent files are never overwritten."]
    (output / "E2_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), constrained_layout=True)
    colors = {"arc": "#2563eb", "sudoku": "#c55a11"}
    for task in args.tasks:
        h = preflight[task]["histograms"]["test"]
        offset = -0.2 if task == "arc" else 0.2
        axes[0].bar(np.arange(1, 17) + offset, np.array(h["counts"]) / h["ever_solved"],
                    width=0.4, color=colors[task], label=task.upper() if task == "arc" else "Sudoku")
        probe = sorted([r for r in aggregates if r["dataset"] == task and r["condition"] == "future_success"], key=lambda r: r["step"])
        q = sorted([r for r in rows if r["row_type"] == "q_head" and r["dataset"] == task
                    and r["condition"] == "future_success"], key=lambda r: r["step"])
        if probe:
            axes[1].errorbar([r["step"] for r in probe], [r["auroc"] for r in probe],
                             yerr=[r["auroc_std"] for r in probe], color=colors[task], marker="o", capsize=3,
                             label=f"{task.upper() if task == 'arc' else 'Sudoku'} MLP-112")
        if q:
            axes[1].plot([r["step"] for r in q], [r["auroc"] for r in q], color=colors[task],
                         marker="s", linestyle="--", label=f"{task.upper() if task == 'arc' else 'Sudoku'} Q-head")
    axes[0].set(xlabel="First exactly correct outer step", ylabel="Fraction of ever-solved examples",
                title="(a) First success on native test", xticks=np.arange(1, 17))
    axes[1].set(xlabel="Outer step t (no success through t)", ylabel="Future-success AUROC",
                title="(b) Predicting later success", xticks=STEPS, ylim=(0.4, 1.02))
    axes[1].axhline(0.5, color="gray", linewidth=1, linestyle=":")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8)
    fig.savefig(output / "e2_first_and_future_success.png", dpi=200)
    fig.savefig(output / "e2_first_and_future_success.pdf")
    plt.close(fig)
    print("\n" + "\n".join(lines[lines.index("## Future Success (Unbalanced Native Test)"):lines.index("## Any-Step Q-Head AUROC (Historical Balanced Test)")]), flush=True)
    print(f"Saved results and figure: {output}", flush=True)


def self_test():
    correct = np.zeros((4, 16), dtype=bool)
    correct[0, 0] = True
    correct[1, 1] = True
    correct[2, -1] = True
    np.testing.assert_array_equal(first_success(correct), [1, 1] + [0] * 13 + [1])
    eligible, labels = future_cohort(correct, 1)
    np.testing.assert_array_equal(eligible, [False, True, True, True])
    np.testing.assert_array_equal(labels[eligible], [1, 1, 0])
    eligible, labels = future_cohort(correct, 2)
    np.testing.assert_array_equal(eligible, [False, False, True, True])
    np.testing.assert_array_equal(labels[eligible], [1, 0])
    values = score_metrics(np.array([0, 1, 0, 1]), np.array([-2., 2., -1., 1.]))
    assert values["auroc"] == values["auprc"] == 1.0
    print("E2 synthetic indexing, strict-future targets and score tests passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=["sudoku", "arc"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1337, 1338, 1339])
    parser.add_argument("--output-dir", default="runs/e2_future_success")
    parser.add_argument("--baseline-dir", default="runs/input_difficulty_baselines_mlp112")
    parser.add_argument("--stage", choices=["all", "preflight", "probes", "qhead", "summary"], default="all")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--min-test-positives", type=int, default=50)
    parser.add_argument("--arc-inference-batch-size", type=int, default=32)
    parser.add_argument("--sudoku-inference-batch-size", type=int, default=128)
    parser.add_argument("--no-final", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    root, output = Path.cwd(), Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = {key: value for key, value in vars(args).items() if key not in ("stage", "self_test")}
    settings["sources"] = [identity(root / "data" / TASKS[task][0] / f"probe_{split}_latents_post.npz")
                           for task in args.tasks for split in ("train", "test")]
    for task in args.tasks:
        settings["sources"] += [identity(root / args.baseline_dir / task / f"seed_{seed}" / "split_indices.npz")
                                 for seed in args.seeds]
        (output / task).mkdir(parents=True, exist_ok=True)
    path = output / "settings.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError("Existing E2 directory uses different sources/settings; choose a new --output-dir")
    atomic_json(path, settings)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"E2 device: {device}; stage={args.stage}", flush=True)
    preflight = make_preflight(root, output, args)
    if args.stage in ("all", "probes"):
        run_probes(root, output, preflight, args, device)
    if args.stage in ("all", "qhead"):
        for task in args.tasks:
            collect_q(root, task, output, args, device)
    summarize(output, preflight, args)


if __name__ == "__main__":
    main()
