"""Five-seed real/shuffled/linear/parity sensitivity controls for S_preq."""

import argparse
import csv
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from trm_probes.analysis.arc_blocks import grouped_blocks, train_pair, codelength_bits as baseline_codelength
from trm_probes.analysis.sudoku_prequential import (
    FRACTIONS, codelength_bits, make_boundaries, paired_balanced_order,
    train_vectorized_probes,
)
from trm_probes.analysis.conditional_predictive import batch_states, train_seed
from trm_probes.analysis.input_baselines import TASKS
from trm_probes.analysis.inference import atomic_json, identity
from trm_probes.analysis.metrics import metric_values, write_csv
from trm_probes.data.groups import load_task_ids


CONDITIONS = ([{"name": f"real_t{t}", "family": "real", "step": t, "level": t} for t in range(2, 17)]
              + [{"name": f"shuffled_t{t}", "family": "shuffled", "step": t, "level": t} for t in (2, 8, 16)]
              + [{"name": f"linear_auc{v:g}", "family": "linear", "step": 16, "level": v} for v in (0.6, 0.75, 0.9, 0.99)]
              + [{"name": f"parity_k{k}", "family": "parity", "step": 16, "level": k} for k in (1, 2, 3, 4, 6, 8)])
RESULT_METRICS = ("h1_L_preq_bits", "h1_L_final_bits", "h1_S_preq_bits",
                  "pair_L_preq_bits", "pair_L_final_bits", "pair_S_preq_bits",
                  "delta_L_preq_bits", "delta_S_preq_bits", "delta_S_preq_bits_per_example",
                  "C1_bits_per_example", "C_pair_bits_per_example", "delta_pred_bits_per_example",
                  "h1_full_pool_auroc", "pair_full_pool_auroc", "h1_full_probe_test_auroc",
                  "pair_full_probe_test_auroc", "predictive_pair_test_auroc")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def random_generator(seed, task, tag):
    tag_id = int.from_bytes(hashlib.sha256(f"{task}:{tag}".encode()).digest()[:4], "little")
    return np.random.default_rng(np.random.SeedSequence([seed, tag_id]))


class OuterStates:
    def __init__(self, path):
        with np.load(path) as saved:
            if (str(saved["latent_timing"]) != "post" or str(saved["pooling"]) != "mean"
                    or not np.array_equal(saved["outer_step_numbers"], np.arange(1, 17))):
                raise ValueError(f"Expected corrected raw-scale mean-pooled states: {path}")
            self.y = saved["raw_accuracies"].max(axis=1).astype(np.float32)
            self.low, self.high = saved["raw_latents_L"], saved["raw_latents_H"]
        if self.low.shape != self.high.shape or self.low.shape[1:] != (16, 512):
            raise ValueError("Expected matching (N,16,512) zL/zH arrays")

    def view(self, step, indices):
        return np.concatenate([self.low[indices, step - 1], self.high[indices, step - 1]], axis=1).astype(np.float32)


def parity_bits(labels, k, generator):
    bits = generator.integers(0, 2, size=(len(labels), k), dtype=np.int8) * 2 - 1
    bits[:, -1] = (2 * labels - 1).astype(np.int8) * bits[:, :-1].prod(axis=1)
    if not np.array_equal(bits.prod(axis=1), 2 * labels - 1):
        raise AssertionError("Parity construction does not match its label")
    return bits.astype(np.float32)


def calibrate_linear(sigma, seed, task, count, output):
    path = output / "synthetic_parameters.npz"
    record_path = output / "calibration.json"
    if path.exists() and record_path.exists():
        with np.load(path) as saved:
            params = {name: saved[name] for name in saved.files}
        if not np.array_equal(params["sigma"], sigma):
            raise ValueError("Saved synthetic noise scale changed")
        return params, json.loads(record_path.read_text())
    generator = random_generator(seed, task, "synthetic_parameters")
    active = sigma > 1e-8
    unit = generator.standard_normal(1024).astype(np.float32)
    unit[~active] = 0
    unit /= np.linalg.norm(unit)
    whitened_unit = np.divide(unit, sigma, out=np.zeros_like(unit), where=active)
    train_noise = generator.standard_normal((count, 1024), dtype=np.float32)
    val_noise = generator.standard_normal((6000, 1024), dtype=np.float32)
    train_noise[:, ~active] = 0
    val_noise[:, ~active] = 0
    y_train = np.arange(count) % 2
    y_val = np.arange(len(val_noise)) % 2
    generator.shuffle(y_train)
    generator.shuffle(y_val)
    signed_direction = (2 * y_train - 1).astype(np.float32)[:, None] * whitened_unit[None, :]
    params = {"sigma": sigma, "unit": unit,
              "parity_gaussian": generator.standard_normal((1024, 8), dtype=np.float32)}
    records = []
    for target in (0.6, 0.75, 0.9, 0.99):
        analytic = float(NormalDist().inv_cdf(target) / (math.sqrt(2) * np.linalg.norm(whitened_unit)))
        lower, upper = 0.0, max(analytic * 4, 1e-5)
        candidates = []
        for iteration in range(12):
            amplitude = float(analytic if iteration == 0 else (lower + upper) / 2)
            model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200, tol=1e-6)
            x = (train_noise + amplitude * signed_direction).astype(np.float32)
            with threadpool_limits(limits=4):
                model.fit(x, y_train)
            if model.n_iter_.max() >= model.max_iter:
                raise ValueError("Auxiliary logistic calibration failed to converge")
            projection = float(model.coef_[0] @ whitened_unit)
            logits = val_noise @ model.coef_[0] + amplitude * (2 * y_val - 1) * projection + model.intercept_[0]
            achieved = float(roc_auc_score(y_val, logits))
            candidates.append((abs(achieved - target), amplitude, achieved, model))
            print(f"  calibration target={target:g}: a={amplitude:.6g}, auxiliary AUROC={achieved:.4f}", flush=True)
            if abs(achieved - target) <= min(0.008, (1-target) * .25):
                break
            if achieved < target:
                lower = amplitude
                if amplitude >= upper * 0.999:
                    upper *= 2
            else:
                upper = amplitude
        _, amplitude, achieved, model = min(candidates, key=lambda item: item[0])
        if abs(achieved - target) > 0.025:
            raise ValueError(f"Could not calibrate linear AUROC {target}: got {achieved}")
        tag = f"{target:g}"
        params[f"amplitude_{tag}"] = np.array(amplitude)
        params[f"logistic_weight_{tag}"] = model.coef_[0]
        params[f"logistic_intercept_{tag}"] = model.intercept_
        records.append({"target_auroc": target, "auxiliary_validation_auroc": achieved,
                        "amplitude": amplitude, "train_examples": count, "validation_examples": 6000,
                        "population_optimal_auroc": NormalDist().cdf(math.sqrt(2) * amplitude * np.linalg.norm(whitened_unit))})
    np.savez_compressed(path, **params)
    record = {"source": "independent synthetic balanced Gaussian train/validation data; no benchmark test tuning",
              "calibrator": "L2 logistic on analytically whitened v; C=1; raw observer features are NOT whitened",
              "sigma_reference": "step16 balanced coding pool, population std per coordinate",
              "parity_projection": "W[j,l]=sigma[j]*G[j,l]/sqrt(k), G standard Gaussian",
              "active_coordinates": int(active.sum()), "linear": records}
    atomic_json(record_path, record)
    return params, record


def shuffled_indices(count, partitions, generator):
    donors = np.arange(count)
    for partition in partitions:
        donors[partition] = generator.permutation(partition)
        if not np.array_equal(np.sort(donors[partition]), np.sort(partition)):
            raise AssertionError("Shuffle crosses a protected partition")
    if not np.array_equal(np.sort(donors), np.arange(count)):
        raise AssertionError("Shuffle is not a permutation")
    return donors


def control_values(condition, raw, indices, task, seed, split, params, partitions):
    family = condition["family"]
    if family == "real":
        return raw.view(condition["step"], indices)
    if family == "shuffled":
        donors = shuffled_indices(len(indices), partitions,
                                  random_generator(seed, task, f"{condition['name']}:{split}"))
        return raw.view(condition["step"], indices[donors])
    count = len(raw.y)
    family_tag = "linear" if family == "linear" else condition["name"]
    generator = random_generator(seed, task, f"{family_tag}:noise:{'test' if split == 'test' else 'train'}")
    noise = generator.standard_normal((count, 1024), dtype=np.float32)
    noise *= params["sigma"]
    signs = 2 * raw.y - 1
    if family == "linear":
        amplitude = params[f"amplitude_{condition['level']:g}"].item()
        noise += (amplitude * signs)[:, None] * params["unit"][None, :]
        return noise[indices]
    k = int(condition["level"])
    bits = parity_bits(raw.y, k, random_generator(seed, task, f"parity_bits:{k}:{'test' if split == 'test' else 'train'}"))
    projection = params["parity_gaussian"][:, :k] * params["sigma"][:, None] / math.sqrt(k)
    with threadpool_limits(limits=4):
        values = bits @ projection.T
    values += noise
    return values[indices]


def build_bank(raw, indices, conditions, task, seed, split, params, partitions, device):
    shape = (len(indices), len(conditions) + 1, 1024)
    bank = torch.empty(shape, dtype=torch.float32, device=device)
    bank[:, 0] = torch.from_numpy(raw.view(1, indices)).to(device)
    for index, condition in enumerate(conditions, 1):
        values = control_values(condition, raw, indices, task, seed, split, params, partitions)
        bank[:, index] = torch.from_numpy(values).to(device)
    return bank


def predict(model, bank, pair_indices, labels, batch_size):
    model.eval()
    logits = []
    with torch.no_grad():
        for start in range(0, len(labels), batch_size):
            batch = bank[start:start + batch_size]
            if pair_indices is None:
                value = model(batch[:, 0]).unsqueeze(0)
            else:
                first = batch[:, 0].unsqueeze(0).expand(len(pair_indices), -1, -1)
                later = batch.index_select(1, pair_indices).permute(1, 0, 2)
                value = model(torch.cat([first, later], dim=-1))
            logits.append(value.float().cpu().numpy())
    return np.concatenate(logits, axis=1)


def model_packs(count, device):
    for start in range(0, count, 15):
        actual = min(15, count-start)
        indices = torch.arange(start+1, start+actual+1, device=device)
        if actual < 15:
            indices = torch.cat([indices, indices[-1:].expand(15-actual)])
        yield indices, actual


def run_prequential(task, seed, raw, test, selected, groups, params, conditions, output, args, device):
    y_pool = raw.y[selected]
    if task == "arc":
        blocks = grouped_blocks(groups[selected], y_pool, seed)
    else:
        order = paired_balanced_order(y_pool, seed)
        boundaries = make_boundaries(len(selected))
        blocks = [order[left:right] for left, right in zip([0] + boundaries[:-1], boundaries)]
    order = np.concatenate(blocks)
    boundaries = np.cumsum([len(block) for block in blocks]).tolist()
    positions = [np.arange(left, right) for left, right in zip([0] + boundaries[:-1], boundaries)]
    path = output / "prequential.json"
    config = {"order_sha256": digest(order), "boundaries": boundaries,
              "selected_sha256": digest(selected), "conditions": conditions, "model_pack_size": 15}
    if path.exists():
        progress = json.loads(path.read_text())
        if progress["config"] != config:
            raise ValueError("Prequential progress differs from reconstructed ordering")
        if progress.get("complete"):
            print(f"Reuse {task}/{seed} prequential costs", flush=True)
            return progress
    else:
        progress = {"config": config, "blocks": [], "final": None, "complete": False}
    np.savez_compressed(output / "coding_order.npz", selected_source_indices=selected, order=order,
                        boundaries=np.array(boundaries))
    bank = build_bank(raw, selected[order], conditions, task, seed, "prequential", params, positions, device)
    y = torch.from_numpy(y_pool[order]).to(device)
    step_indices = torch.arange(1, len(conditions) + 1, device=device)
    completed = {row["block"] for row in progress["blocks"]}
    for block_index, end in enumerate(boundaries):
        if block_index in completed:
            continue
        start = 0 if block_index == 0 else boundaries[block_index - 1]
        overlap = len(set(groups[selected[order[:start]]]).intersection(groups[selected[order[start:end]]]))
        if task == "arc" and overlap:
            raise AssertionError("ARC task crossed a training/encoding boundary")
        started = time.perf_counter()
        if block_index == 0:
            baseline_cost, costs = float(end), np.full(len(conditions), float(end))
        else:
            print(f"{task}/{seed} block {block_index}: train={start}, encode={end-start}, group overlap={overlap}", flush=True)
            model_seed = seed * 100 + block_index
            base, duplicate = train_pair(bank[:, 0], bank[:, 0], y, np.arange(start), args, model_seed)
            baseline_cost = baseline_codelength(base, bank[:, 0], y, np.arange(start, end), args.eval_batch_size)
            del base, duplicate
            packed_costs = []
            for packed_indices, actual in model_packs(len(conditions), device):
                models = train_vectorized_probes(bank, y, start, packed_indices, 0, args, model_seed)
                packed_costs.append(codelength_bits(models, bank, y, start, end, packed_indices, 0, args.eval_batch_size)[:actual])
                del models
            costs = np.concatenate(packed_costs)
        progress["blocks"].append({"block": block_index, "train_examples": start, "encode_examples": end-start,
                                   "encode_end": end, "train_encode_task_overlap": overlap,
                                   "train_positive_fraction": float(y[:start].mean()) if start else None,
                                   "encode_positive_fraction": float(y[start:end].mean()),
                                   "h1_codelength_bits": baseline_cost, "pair_codelength_bits": costs.tolist(),
                                   "seconds": time.perf_counter() - started})
        atomic_json(path, progress)
        print(f"  saved block {block_index}: h1={baseline_cost:.3f} bits, pairs={costs.min():.3f}..{costs.max():.3f}, {time.perf_counter()-started:.1f}s", flush=True)
    if progress["final"] is None:
        # ARC's established full-pool estimator uses original pool order, not grouped order.
        if task == "arc":
            inverse = torch.from_numpy(np.argsort(order)).to(device)
            for column in range(bank.shape[1]):
                bank[:, column] = bank[:, column].index_select(0, inverse)
            y = torch.from_numpy(y_pool).to(device)
        test_indices = np.arange(len(test.y))
        test_bank = build_bank(test, test_indices, conditions, task, seed, "test", params, [test_indices], device)
        model_seed = seed * 100 + len(boundaries)
        print(f"{task}/{seed}: full-pool fits and held-out evaluation", flush=True)
        base, duplicate = train_pair(bank[:, 0], bank[:, 0], y, np.arange(len(y)), args, model_seed)
        base_pool = predict(base, bank, None, y, args.eval_batch_size)[0]
        base_test = predict(base, test_bank, None, test.y, args.eval_batch_size)[0]
        base_final = baseline_codelength(base, bank[:, 0], y, np.arange(len(y)), args.eval_batch_size)
        del base, duplicate
        pool_logits, test_logits, costs = [], [], []
        for packed_indices, actual in model_packs(len(conditions), device):
            models = train_vectorized_probes(bank, y, len(y), packed_indices, 0, args, model_seed)
            pool_logits.append(predict(models, bank, packed_indices, y, args.eval_batch_size)[:actual])
            test_logits.append(predict(models, test_bank, packed_indices, test.y, args.eval_batch_size)[:actual])
            costs.append(codelength_bits(models, bank, y, 0, len(y), packed_indices, 0, args.eval_batch_size)[:actual])
            del models
        pair_pool, pair_test, final_costs = np.concatenate(pool_logits), np.concatenate(test_logits), np.concatenate(costs)
        pool_labels = y.cpu().numpy()
        progress["final"] = {"h1_L_final_bits": base_final, "pair_L_final_bits": final_costs.tolist(),
                             "h1_full_pool_auroc": float(roc_auc_score(pool_labels, base_pool)),
                             "pair_full_pool_auroc": [float(roc_auc_score(pool_labels, value)) for value in pair_pool],
                             "h1_full_probe_test_auroc": float(roc_auc_score(test.y, base_test)),
                             "pair_full_probe_test_auroc": [float(roc_auc_score(test.y, value)) for value in pair_test]}
        np.savez_compressed(output / "full_pool_probe_predictions.npz", h1_pool_logits=base_pool,
                            pair_pool_logits=pair_pool, pool_labels=pool_labels, h1_test_logits=base_test,
                            pair_test_logits=pair_test, test_labels=test.y)
        linear_diagnostics = {}
        for column, condition in enumerate(conditions, 1):
            if condition["family"] != "linear":
                continue
            key = f"{condition['level']:g}"
            sigma = params["sigma"]
            weight = np.divide(params[f"logistic_weight_{key}"], sigma,
                               out=np.zeros_like(sigma, dtype=np.float64), where=sigma > 1e-8)
            pool_score = bank[:, column].cpu().numpy() @ weight
            test_score = test_bank[:, column].cpu().numpy() @ weight
            linear_diagnostics[condition["name"]] = {
                "pool_v_only_auroc": float(roc_auc_score(pool_labels, pool_score)),
                "test_v_only_auroc": float(roc_auc_score(test.y, test_score))}
        progress["linear_v_only_diagnostics"] = linear_diagnostics
        del test_bank
    progress["complete"] = True
    atomic_json(path, progress)
    del bank, y
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return progress


def run_predictive(task, seed, raw, test, train_idx, val_idx, params, conditions, output, args, device):
    path = output / "predictive.json"
    if path.exists():
        return json.loads(path.read_text())
    native = np.arange(len(raw.y))
    test_indices = np.arange(len(test.y))
    predictive_args = SimpleNamespace(epochs=20, batch_size=32, eval_batch_size=128, lr=args.lr, weight_decay=args.weight_decay)
    rows = []
    for start in range(0, len(conditions), 15):
        pack_path = output / f"predictive_pack_{start//15}.json"
        if pack_path.exists():
            rows.extend(json.loads(pack_path.read_text()))
            continue
        actual = conditions[start:start+15]
        padded = actual + [actual[-1]] * (15-len(actual))
        bank = build_bank(raw, native, padded, task, seed, "predictive", params, [train_idx, val_idx], device)
        test_bank = build_bank(test, test_indices, padded, task, seed, "test", params, [test_indices], device)
        print(f"{task}/{seed}: unchanged held-out training, fixed 15-model pack {start//15}", flush=True)
        packed = train_seed(task, seed, bank[:, :, :512], bank[:, :, 512:], raw.y.astype(np.int64),
                           train_idx, val_idx, test_bank[:, :, :512], test_bank[:, :, 512:],
                           test.y.astype(np.int64), list(range(2, 17)), predictive_args, device)[:len(actual)]
        for row, condition in zip(packed, actual):
            row["condition"] = condition["name"]
            row["step_t_index"] = condition["step"] if condition["family"] in ("real", "shuffled") else None
        atomic_json(pack_path, packed)
        rows.extend(packed)
        del bank, test_bank
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    atomic_json(path, rows)
    return rows


def reuse_real_predictive(root, task, seed, conditions, output):
    expected = [f"real_t{step}" for step in range(2, 17)]
    if [row["name"] for row in conditions[:15]] != expected:
        return
    path = output / "predictive_pack_0.json"
    if path.exists():
        return
    source = root / "results/conditional_gain_tables_3seed/predictive_information_per_seed.csv"
    with source.open(newline="") as file:
        selected = [row for row in csv.DictReader(file) if row["dataset"] == task and int(row["seed"]) == seed]
    if len(selected) != 15 or sorted(int(row["step_t_index"]) for row in selected) != list(range(2, 17)):
        return
    rows = []
    integers = {"seed", "step_t_index", "test_examples", "h1_best_epoch", "h1_ht_best_epoch"}
    for row in sorted(selected, key=lambda value: int(value["step_t_index"])):
        parsed = {key: value if key == "dataset" else int(value) if key in integers else float(value)
                  for key, value in row.items()}
        parsed["condition"] = f"real_t{parsed['step_t_index']}"
        rows.append(parsed)
    atomic_json(path, rows)
    atomic_json(output / "real_predictive_provenance.json", {
        "source": identity(source), "dataset": task, "seed": seed,
        "note": "Canonical fixed-split 15-model real-step results; exact ARC seed-1337 reproduction verified independently."})


def combine(task, seed, conditions, preq, predictive, calibration):
    base_preq = sum(row["h1_codelength_bits"] for row in preq["blocks"])
    base_final = preq["final"]["h1_L_final_bits"]
    n = preq["config"]["boundaries"][-1]
    rows = []
    for index, (condition, pred) in enumerate(zip(conditions, predictive)):
        pair_preq = sum(row["pair_codelength_bits"][index] for row in preq["blocks"])
        pair_final = preq["final"]["pair_L_final_bits"][index]
        row = {"dataset": task, "seed": seed, "condition": condition["name"], "family": condition["family"],
               "reference_step": condition["step"], "level": condition["level"], "coding_examples": n,
               "h1_L_preq_bits": base_preq, "h1_L_final_bits": base_final, "h1_S_preq_bits": base_preq-base_final,
               "pair_L_preq_bits": pair_preq, "pair_L_final_bits": pair_final, "pair_S_preq_bits": pair_preq-pair_final,
               "delta_L_preq_bits": base_preq-pair_preq,
               "delta_S_preq_bits": (base_preq-base_final)-(pair_preq-pair_final),
               "delta_S_preq_bits_per_example": ((base_preq-base_final)-(pair_preq-pair_final))/n,
               "C1_bits_per_example": pred["C1_bits_per_example"], "C_pair_bits_per_example": pred["C1t_bits_per_example"],
               "delta_pred_bits_per_example": pred["delta_I_bits_per_example"],
               "h1_full_pool_auroc": preq["final"]["h1_full_pool_auroc"],
               "pair_full_pool_auroc": preq["final"]["pair_full_pool_auroc"][index],
               "h1_full_probe_test_auroc": preq["final"]["h1_full_probe_test_auroc"],
               "pair_full_probe_test_auroc": preq["final"]["pair_full_probe_test_auroc"][index],
               "predictive_pair_test_auroc": pred["h1_ht_auroc"]}
        for name in ("h1_L_preq_bits", "h1_L_final_bits", "h1_S_preq_bits", "pair_L_preq_bits", "pair_L_final_bits", "pair_S_preq_bits"):
            row[name + "_per_example"] = row[name] / n
        row["linear_auxiliary_auroc"] = next((value["auxiliary_validation_auroc"] for value in calibration["linear"]
                                            if condition["family"] == "linear" and value["target_auroc"] == condition["level"]), None)
        diagnostic = preq.get("linear_v_only_diagnostics", {}).get(condition["name"], {})
        row["linear_pool_v_only_auroc"] = diagnostic.get("pool_v_only_auroc")
        row["linear_test_v_only_auroc"] = diagnostic.get("test_v_only_auroc")
        rows.append(row)
    return rows


def summarize(output, conditions):
    rows, blocks = [], []
    for path in sorted(output.glob("*/seed_*/results.json")):
        rows.extend(json.loads(path.read_text()))
        preq = json.loads(path.with_name("prequential.json").read_text())
        for block in preq["blocks"]:
            for index, condition in enumerate(conditions):
                blocks.append({"dataset": rows[-1]["dataset"], "seed": rows[-1]["seed"], "condition": condition["name"],
                               **{key: value for key, value in block.items() if key != "pair_codelength_bits"},
                               "pair_codelength_bits": block["pair_codelength_bits"][index]})
    if not rows:
        return
    write_csv(output / "per_seed_results.csv", rows)
    write_csv(output / "blockwise_diagnostics.csv", blocks)
    by_key = {(row["dataset"], row["seed"], row["condition"]): row for row in rows}
    contrasts = []
    for task, seed in sorted({(row["dataset"], row["seed"]) for row in rows}):
        for step in (2, 8, 16):
            real = by_key.get((task, seed, f"real_t{step}"))
            shuffled = by_key.get((task, seed, f"shuffled_t{step}"))
            if real is None or shuffled is None:
                continue
            contrasts.append({"dataset": task, "seed": seed, "step": step,
                              "S_shuffled_minus_S_real_bits_per_example":
                                  shuffled["pair_S_preq_bits_per_example"] - real["pair_S_preq_bits_per_example"],
                              "C_shuffled_minus_C_real_bits_per_example":
                                  shuffled["C_pair_bits_per_example"] - real["C_pair_bits_per_example"]})
    contrast_summary = []
    if contrasts:
        write_csv(output / "matched_null_per_seed.csv", contrasts)
        for task, step in sorted({(row["dataset"], row["step"]) for row in contrasts}):
            selected = [row for row in contrasts if row["dataset"] == task and row["step"] == step]
            result = {"dataset": task, "step": step, "num_seeds": len(selected)}
            for metric in ("S_shuffled_minus_S_real_bits_per_example", "C_shuffled_minus_C_real_bits_per_example"):
                values = np.array([row[metric] for row in selected])
                result[metric+"_mean"] = float(values.mean())
                result[metric+"_std"] = float(values.std(ddof=1)) if len(values)>1 else 0.0
            contrast_summary.append(result)
        write_csv(output / "matched_null_summary.csv", contrast_summary)
    aggregates = []
    metrics = list(RESULT_METRICS) + [name + "_per_example" for name in
        ("h1_L_preq_bits", "h1_L_final_bits", "h1_S_preq_bits", "pair_L_preq_bits", "pair_L_final_bits", "pair_S_preq_bits")]
    for task in ("arc", "sudoku"):
        for condition in conditions:
            selected = [row for row in rows if row["dataset"] == task and row["condition"] == condition["name"]]
            if not selected:
                continue
            result = {"dataset": task, "condition": condition["name"], "family": condition["family"],
                      "reference_step": condition["step"], "level": condition["level"], "num_seeds": len(selected)}
            for metric in metrics:
                values = np.array([row[metric] for row in selected])
                result[metric + "_mean"] = float(values.mean())
                result[metric + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            for metric in ("linear_auxiliary_auroc", "linear_pool_v_only_auroc", "linear_test_v_only_auroc"):
                values = [value[metric] for value in selected if value[metric] is not None]
                result[metric + "_mean"] = float(np.mean(values)) if values else None
                result[metric + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0 if values else None
            aggregates.append(result)
    write_csv(output / "summary.csv", aggregates)
    lines = ["# Epiplexity Proxy Sensitivity Controls", "",
             "The estimator is unchanged: S_preq = L_preq - L_final. Costs are summed unweighted BCE / ln(2). "
             "Fresh plain ReLU MLP-112s use 20 epochs, AdamW lr=1e-4, weight_decay=.01, clipping 1, "
             "batch 256 and float32 for coding. There is no validation selection within a prefix. "
             "The first block costs one bit/example. Full probes are fitted and evaluated on the complete coding pool.", "",
             "Fractions: 2, 5, 10, 20, 40, 60, 80, 100%. Balance seed 42; paired ordering/model/control-generation seeds 1337..1341. "
             "ARC uses the existing whole-base-task packing near those boundaries; Sudoku uses the existing "
             "class-interleaved paired order. Corrected actual outer steps 1..16 are used, with raw feature scale "
             "and no added standardization. The label is unchanged: correct at ANY of the 16 actual outer steps "
             "(`raw_accuracies.max(axis=1)`), not final-step correctness alone. ARC full-pool fits retain the original pool order. "
             "Only the appended 1024-d feature changes in [z1; v]. Dimensions are 1024 for baseline and 2048 for pairs.", "",
             "Shuffled controls permute within each coding block, and separately within predictive train/val/test "
             "partitions, rather than importing donor states across protected boundaries. Linear controls use "
             "v=a(2S-1)u+sigma*epsilon; u is a unit vector and sigma is coordinate-wise population std of real "
             "step-16 states on the fixed coding pool. Amplitudes target logistic AUROC .6/.75/.9/.99 using "
             "independent synthetic calibration data, not the benchmark test. Calibration logistic fits whitened "
             "synthetic features only; MLP observers always receive raw-scale v. Zero-spread coordinates carry "
             "neither synthetic noise nor signal. Parity uses product(b)=2S-1 and W=diag(sigma)G/sqrt(k), "
             "with G standard Gaussian, so expected total signal variance does not grow with k.", "",
             "Synthetic controls intentionally use labels to construct both coding and test features. They validate "
             "observer/estimator behavior, not real-world predictive generalization or intrinsic epiplexity. "
             "Positive Delta S means S(z1)-S(z1,v); it is a reduction, not the pair's standalone complexity. "
             "Noise may change finite-probe optimization even when it adds no population label information.", "",
             "Numerical control: use the original 15-model vector packing for all pair fits. The final "
             "pack is padded with independent duplicate probes whose outputs are discarded. Changing "
             "BF16 vector packing was found to affect predictive checkpoint selection in the pilot, "
             "so pilot results are not combined with this matched run.", "",
             "Existing canonical three-seed real-step predictive rows are reused; the two additional "
             "predictive seeds and all synthetic-control fits are computed here. All prequential costs "
             "are recomputed with matched packing. Provenance is saved per reused seed. A separate "
             "15-model reproduction check matched every previous ARC seed-1337 paired codelength exactly.", "",
             "Predictive gains reuse the existing conditional-information training function: the original fixed "
             "split seed 1337, native training pool, grouped 90/10 split, balanced held-out test, 20 epochs, "
             "batch 32, class-weighted BCE, bfloat16 training, and highest validation accuracy at .5. "
             "Held-out codelength is unweighted. Do not confuse these selected predictive probes with the "
             "unweighted fixed-epoch full-coding-pool probes; both AUROCs are saved. SD is sample SD over seeds.", "",
             "| Dataset | Condition | Seeds | Delta pred (bits/ex) | Delta S (bits/ex) | Full-pool probe test AUROC |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in aggregates:
        lines.append(f"| {row['dataset']} | {row['condition']} | {row['num_seeds']} | "
                     f"{row['delta_pred_bits_per_example_mean']:.5f} +/- {row['delta_pred_bits_per_example_std']:.5f} | "
                     f"{row['delta_S_preq_bits_per_example_mean']:.5f} +/- {row['delta_S_preq_bits_per_example_std']:.5f} | "
                     f"{row['pair_full_probe_test_auroc_mean']:.4f} +/- {row['pair_full_probe_test_auroc_std']:.4f} |")
    lines += ["", "Per-seed and aggregate CSVs include absolute L_preq, L_final, S_preq for baseline/pair, "
              "their bits/example versions, conditional differences, and coding-pool/test AUROCs. "
              "Block diagnostics and ordering indices are also retained. Completed seeds/blocks resume automatically."]
    if contrast_summary:
        lines += ["", "## Matched Real-versus-Shuffled Contrasts", "",
                  "These are paired comparisons of existing results, not a redefinition of S_preq. "
                  "Both inputs have 2048 dimensions. Positive S(shuffled)-S(real) means the real channel "
                  "has less coding overhead than its shuffled counterpart. SD is calculated across paired "
                  "seed differences, not by subtracting independent standard deviations.", "",
                  "| Dataset | Step | Seeds | S(shuffled)-S(real), bits/ex | C(shuffled)-C(real), bits/ex |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for row in contrast_summary:
            s = "S_shuffled_minus_S_real_bits_per_example"
            c = "C_shuffled_minus_C_real_bits_per_example"
            lines.append(f"| {row['dataset']} | {row['step']} | {row['num_seeds']} | "
                         f"{row[s+'_mean']:.6f} +/- {row[s+'_std']:.6f} | "
                         f"{row[c+'_mean']:.6f} +/- {row[c+'_std']:.6f} |")
    lines += ["", "## Interpretation", "",
              "Compare parity orders within the range the full-pool probe actually learns. Low overhead "
              "at an unlearned high parity order does not establish low complexity: inspect L_final and "
              "the full-pool probe's held-out AUROC. The selected predictive probe uses the original "
              "different batch size, training pool and selection rule, so its capacity under that budget "
              "can differ from the fixed-epoch coding probe. S_preq is observer-dependent learning "
              "overhead, not an established intrinsic complexity estimator. Shuffled/nuisance features "
              "can change it through fitting and optimization. The matched-null contrasts quantify "
              "real versus shuffled channels without changing the original statistic.", "",
              "The scatter is saved with seed-SD error bars and as a clearer mean-only variant "
              "(`sensitivity_scatter_means.png` / `.pdf`). Markers include every real step; only the "
              "real endpoints and one shuffled endpoint are annotated to avoid label crowding. "
              "Seed SD is not a test-sampling confidence interval."]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_scatter(aggregates, output, show_std=True)
    plot_scatter(aggregates, output, show_std=False)


def plot_scatter(aggregates, output, show_std):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    styles = {"real": ("o", "#355c7d"), "shuffled": ("X", "#777777"),
              "linear": ("^", "#cb842f"), "parity": ("s", "#518d75")}
    for ax, task in zip(axes, ("arc", "sudoku")):
        ax.axhline(0, color=".7", linewidth=.8)
        ax.axvline(0, color=".7", linewidth=.8)
        for family, (marker, color) in styles.items():
            selected = [row for row in aggregates if row["dataset"] == task and row["family"] == family]
            if not selected:
                continue
            x = [row["delta_pred_bits_per_example_mean"] for row in selected]
            y = [row["delta_S_preq_bits_per_example_mean"] for row in selected]
            ax.errorbar(x, y, xerr=[row["delta_pred_bits_per_example_std"] for row in selected] if show_std else None,
                        yerr=[row["delta_S_preq_bits_per_example_std"] for row in selected] if show_std else None,
                        fmt=marker, color=color, markersize=5, capsize=2, linestyle="none", label=family.title())
            for row, xx, yy in zip(selected, x, y):
                label = (f"t{row['reference_step']}" if family in ("real", "shuffled")
                         else f"{row['level']:g}" if family == "linear" else f"k{int(row['level'])}")
                if family == "real" and row["reference_step"] not in (2, 16):
                    continue
                if family == "shuffled" and row["reference_step"] != 16:
                    continue
                if family == "real":
                    offset = (-28, -8) if row["reference_step"] == 2 and task == "arc" else (-18, 16)
                    if row["reference_step"] == 16 and task == "sudoku":
                        offset = (2, -20)
                elif family == "shuffled":
                    label, offset = "s16", (8, 11) if task == "arc" else (-18, -19)
                elif family == "parity":
                    offset = {1: (6, 12), 2: (6, -12), 3: (6, 6), 4: (6, -8),
                              6: (-18, 10) if task == "arc" else (6, 8),
                              8: (8, -17) if task == "arc" else (6, 8)}[int(row["level"])]
                else:
                    offset = (-18, -16) if row["level"] == .6 else (6, 6)
                ax.annotate(label, (xx, yy), xytext=offset, textcoords="offset points", fontsize=7,
                            arrowprops={"arrowstyle": "-", "color": color, "linewidth": .5})
        ax.set_title(task.upper() if task == "arc" else "Sudoku")
        ax.set_xlabel("Conditional predictive information gain (bits/ex.)")
        ax.set_ylabel("Conditional epiplexity proxy gain (bits/ex.)")
        ax.grid(alpha=.15)
        ax.margins(x=.12, y=.15)
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=8, loc="upper left")
    stem = "sensitivity_scatter" if show_std else "sensitivity_scatter_means"
    fig.savefig(output / f"{stem}.png", dpi=200)
    fig.savefig(output / f"{stem}.pdf")
    plt.close(fig)


def self_test():
    generator = np.random.default_rng(1)
    labels = np.arange(128) % 2
    for k in (1, 2, 3, 4, 6, 8):
        bits = parity_bits(labels, k, generator)
        np.testing.assert_array_equal(bits.prod(axis=1), 2*labels-1)
    partitions = [np.arange(64), np.arange(64, 128)]
    donors = shuffled_indices(128, partitions, generator)
    assert (donors[:64] < 64).all() and (donors[64:] >= 64).all()
    values = generator.normal(size=(32, 3, 1024)).astype(np.float32)
    idx = np.array([8, 2, 5])
    cpu = torch.device("cpu")
    old = batch_states(values[:, :, :512], values[:, :, 512:], idx, cpu)
    bank = torch.from_numpy(values)
    new = batch_states(bank[:, :, :512], bank[:, :, 512:], idx, cpu)
    torch.testing.assert_close(old, new, rtol=0, atol=0)
    args = SimpleNamespace(epochs=2, batch_size=8, eval_batch_size=16, lr=1e-4, weight_decay=.01)
    y = torch.from_numpy((np.arange(32) % 2).astype(np.float32))
    packed = train_vectorized_probes(bank, y, 24, torch.tensor([1]), 0, args, 133701)
    pair = torch.cat([bank[:, 0], bank[:, 1]], dim=1)
    independent, duplicate = train_pair(pair, pair, y, np.arange(24), args, 133701)
    with torch.no_grad():
        torch.testing.assert_close(packed(pair.unsqueeze(0))[0], independent(pair), atol=2e-6, rtol=2e-6)
    print("PASS: parity labels, partition-safe permutations, NumPy/Tensor loader equivalence, independent/vectorized training.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=["arc", "sudoku"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1337, 1338, 1339])
    parser.add_argument("--only", nargs="+", choices=[row["name"] for row in CONDITIONS])
    parser.add_argument("--output-dir", default="runs/epiplexity-controls")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--recompute-real-predictive", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.self_test:
        self_test()
        return
    root = Path.cwd()
    output = root / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    conditions = [row for row in CONDITIONS if args.only is None or row["name"] in args.only]
    sources = [root / "results/arc/grouped_prequential_sensitivity/run_state.json",
               root / "results/conditional_gain_tables_3seed/metadata.json",
               root / "results/conditional_gain_tables_3seed/predictive_information_per_seed.csv"]
    for task in args.tasks:
        folder, train_name, test_name = TASKS[task]
        parent = root / "data" / folder
        sources += [parent / "probe_train_latents_post.npz", parent / "probe_test_balanced_latents_post.npz",
                    parent / "identifiers.json", parent / "probe_test_balanced_indices.npy"]
        sources += [parent / name / filename for name in (train_name, test_name)
                    for filename in ("all__puzzle_identifiers.npy", "all__puzzle_indices.npy", "all__group_indices.npy")]
    config = {"tasks": args.tasks, "seeds": args.seeds, "conditions": conditions, "balance_seed": 42,
              "fractions": FRACTIONS, "epochs": 20, "batch_size": 256, "eval_batch_size": 1024,
              "lr": 1e-4, "weight_decay": .01, "noise_reference_step": 16,
              "sources": [identity(path) for path in sources], "model_pack_size": 15,
              "reuse_real_predictive": not args.recompute_real_predictive, "version": 2}
    path = output / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Existing run configuration/sources differ; choose a new output directory")
    atomic_json(path, config)
    if args.summarize_only:
        summarize(output, conditions)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    protocol = SimpleNamespace(epochs=20, batch_size=256, eval_batch_size=1024, lr=1e-4, weight_decay=.01)
    metadata = json.loads((root / "results/conditional_gain_tables_3seed/metadata.json").read_text())
    print(f"Device {device}; {len(conditions)} conditions; seeds {args.seeds}; unchanged S_preq estimator", flush=True)
    for task in args.tasks:
        folder_name, train_name, _ = TASKS[task]
        folder = root / "data" / folder_name
        print(f"Loading {task} corrected states...", flush=True)
        raw = OuterStates(folder / "probe_train_latents_post.npz")
        test = OuterStates(folder / "probe_test_balanced_latents_post.npz")
        if test.y.sum() * 2 != len(test.y):
            raise ValueError("Historical test selection must be balanced")
        generator = np.random.default_rng(42)
        positive, negative = [np.flatnonzero(raw.y == value) for value in (1, 0)]
        count = min(len(positive), len(negative))
        selected = np.concatenate([generator.choice(positive, count, replace=False), generator.choice(negative, count, replace=False)])
        groups = load_task_ids(str(folder / train_name), len(raw.y))
        splitter = GroupShuffleSplit(n_splits=1, test_size=.1, random_state=1337)
        train_idx, val_idx = next(splitter.split(np.arange(len(raw.y)), raw.y, groups=groups))
        split_hash = digest(np.concatenate([train_idx, val_idx]))
        if split_hash != metadata["split_metadata"][task]["split_sha256"]:
            raise ValueError("Predictive training/validation split differs from prior experiment")
        if task == "arc":
            reference = json.loads((root / "results/arc/grouped_prequential_sensitivity/run_state.json").read_text())
            if not np.array_equal(selected, reference["selected_source_indices"]):
                raise ValueError("ARC balanced pool differs from grouped sensitivity experiment")
            test_dir = folder / TASKS[task][2]
            native_test_count = int(np.load(test_dir / "all__puzzle_indices.npy")[-1])
            test_groups = load_task_ids(str(test_dir), native_test_count)
            if np.intersect1d(groups, test_groups).size:
                raise ValueError("ARC native train/test base tasks overlap")
        sigma = raw.view(16, selected).std(axis=0, dtype=np.float64).astype(np.float32)
        print(f"{task}: coding N={len(selected)}, test N={len(test.y)}, native train/val={len(train_idx)}/{len(val_idx)}", flush=True)
        for seed in args.seeds:
            seed_output = output / task / f"seed_{seed}"
            seed_output.mkdir(parents=True, exist_ok=True)
            if (seed_output / "results.json").exists():
                print(f"Reuse completed {task}/{seed}", flush=True)
                continue
            params, calibration = calibrate_linear(sigma, seed, task, len(selected), seed_output)
            preq = run_prequential(task, seed, raw, test, selected, groups, params, conditions, seed_output, protocol, device)
            if not args.recompute_real_predictive:
                reuse_real_predictive(root, task, seed, conditions, seed_output)
            predictive = run_predictive(task, seed, raw, test, train_idx, val_idx, params, conditions, seed_output, protocol, device)
            rows = combine(task, seed, conditions, preq, predictive, calibration)
            atomic_json(seed_output / "results.json", rows)
            summarize(output, conditions)
            print(f"Completed {task}/{seed}; wrote per-seed and aggregate tables", flush=True)
        del raw, test
        gc.collect()
    summarize(output, conditions)
    print(f"Completed experiment: {output / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
