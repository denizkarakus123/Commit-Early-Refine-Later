import argparse
import gc
import os
from contextlib import nullcontext

import numpy as np
import torch
from tqdm import tqdm


from trm_probes.data.collect_outer import (
    TASK_DEFAULTS,
    build_config,
    infer_task,
    load_model_checkpoint,
    pool_latent_stack,
    read_metadata,
)
from trm.models.architectures.trm import TinyRecursiveReasoningModel_ACTV1


def save_latents(path, end_idx, latents_h, latents_l, accuracies, args, config):
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        path,
        raw_latents_H=latents_h[:end_idx],
        raw_latents_L=latents_l[:end_idx],
        raw_accuracies=accuracies[:end_idx],
        pooling=np.array(args.pooling),
        latent_family=np.array("inner"),
        inner_outer_step=np.int64(1),
        H_cycles=np.int64(config["H_cycles"]),
        L_cycles=np.int64(config["L_cycles"]),
    )


def load_reference_accuracies(path, num_samples, num_steps):
    if path is None:
        return None
    with np.load(path, mmap_mode="r") as data:
        accuracies = np.asarray(data["raw_accuracies"], dtype=np.float32)
    expected = (num_samples, num_steps)
    if accuracies.shape != expected:
        raise ValueError(f"{path} has raw_accuracies shape {accuracies.shape}; expected {expected}")
    print(f"Reusing solvability trajectories from {path}.")
    return accuracies


def main():
    parser = argparse.ArgumentParser(
        description="Collect pooled z_L/z_H microstates generated during the first TRM outer update."
    )
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--labels-npz", default=None, help="Existing matching outer-latent NPZ whose accuracies supply labels")
    parser.add_argument("--task", choices=["arc", "sudoku"], default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--num-puzzle-identifiers", type=int, default=None)
    parser.add_argument("--halt-max-steps", type=int, default=16)
    parser.add_argument("--H-cycles", type=int, default=3)
    parser.add_argument("--L-cycles", type=int, default=None)
    parser.add_argument("--H-layers", type=int, default=0)
    parser.add_argument("--L-layers", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--expansion", type=float, default=4.0)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--pos-encodings", default="rope")
    parser.add_argument("--forward-dtype", default="float32")
    parser.add_argument("--puzzle-emb-len", type=int, default=16)
    parser.add_argument("--mlp-t", action="store_true")
    parser.add_argument(
        "--pooling",
        choices=["mean"],
        default="mean",
    )
    args = parser.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_file)), exist_ok=True)

    if args.task is None:
        args.task = infer_task(args.data_dir)
    metadata = read_metadata(args.data_dir)
    config = build_config(args, metadata)
    checkpoint = args.checkpoint or TASK_DEFAULTS[args.task]["checkpoint"]
    num_inner_l = config["H_cycles"] * config["L_cycles"]
    num_inner_h = config["H_cycles"]

    print(f"Task: {args.task}")
    print(
        f"Config: H_cycles={config['H_cycles']}, L_cycles={config['L_cycles']}, "
        f"inner z_L steps={num_inner_l}, inner z_H steps={num_inner_h}"
    )
    print(f"Pooling: {args.pooling}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = TinyRecursiveReasoningModel_ACTV1(config).to(device)
    model.eval()
    load_model_checkpoint(model, checkpoint, device)

    inputs = np.load(os.path.join(args.data_dir, "all__inputs.npy"), mmap_mode="r")
    labels = np.load(os.path.join(args.data_dir, "all__labels.npy"), mmap_mode="r")
    puzzle_identifiers = np.load(os.path.join(args.data_dir, "all__puzzle_identifiers.npy"))
    puzzle_indices = np.load(os.path.join(args.data_dir, "all__puzzle_indices.npy"))
    num_samples = inputs.shape[0]
    num_steps = config["halt_max_steps"]
    hidden_dim = config["hidden_size"]
    print(f"Total samples: {num_samples}")

    reference_accuracies = load_reference_accuracies(args.labels_npz, num_samples, num_steps)
    all_h = np.zeros((num_samples, num_inner_h, hidden_dim), dtype=np.float16)
    all_l = np.zeros((num_samples, num_inner_l, hidden_dim), dtype=np.float16)
    all_accuracies = (
        reference_accuracies.copy()
        if reference_accuracies is not None
        else np.zeros((num_samples, num_steps), dtype=np.float32)
    )

    start_point = 0
    if os.path.exists(args.out_file):
        try:
            with np.load(args.out_file) as saved:
                saved_h = saved["raw_latents_H"]
                saved_l = saved["raw_latents_L"]
                if saved_h.shape[1:] != all_h.shape[1:] or saved_l.shape[1:] != all_l.shape[1:]:
                    raise ValueError("saved inner trajectory shape does not match this configuration")
                start_point = saved_h.shape[0]
                all_h[:start_point] = saved_h
                all_l[:start_point] = saved_l
                if reference_accuracies is None:
                    all_accuracies[:start_point] = saved["raw_accuracies"]
            print(f"Resuming from sample {start_point}/{num_samples}.")
        except Exception as exc:
            print(f"Could not resume from {args.out_file}: {exc}. Starting from scratch.")
            start_point = 0

    sample_indices = np.arange(num_samples)
    sample_pid_rows = np.searchsorted(puzzle_indices, sample_indices, side="right") - 1
    sample_pids = puzzle_identifiers[sample_pid_rows]

    for start_idx in tqdm(range(start_point, num_samples, args.batch_size)):
        end_idx = min(start_idx + args.batch_size, num_samples)
        current_bs = end_idx - start_idx
        batch_inputs = inputs[start_idx:end_idx].copy()
        batch_labels = labels[start_idx:end_idx].copy()
        batch = {
            "inputs": torch.from_numpy(batch_inputs).long().to(device),
            "puzzle_identifiers": torch.from_numpy(sample_pids[start_idx:end_idx].copy()).long().to(device),
        }

        amp_context = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else nullcontext()
        )
        with torch.no_grad(), amp_context:
            carry = model.initial_carry(batch)
            carry.inner_carry.z_H = carry.inner_carry.z_H.to(device)
            carry.inner_carry.z_L = carry.inner_carry.z_L.to(device)
            carry.steps = carry.steps.to(device)
            carry.halted = carry.halted.to(device)
            carry.current_data = {key: value.to(device) for key, value in carry.current_data.items()}

            model.inner.capture_micro_latents = True
            next_carry, outputs = model(carry, batch)
            model.inner.capture_micro_latents = False

            stack_h = torch.stack(model.inner.micro_latents_H, dim=1).float()
            stack_l = torch.stack(model.inner.micro_latents_L, dim=1).float()
            pooled_h = pool_latent_stack(stack_h, args.pooling, batch_inputs, config["puzzle_emb_len"])
            pooled_l = pool_latent_stack(stack_l, args.pooling, batch_inputs, config["puzzle_emb_len"])

            if reference_accuracies is None:
                masks = batch_labels != 0
                predictions = [torch.argmax(outputs["logits"], dim=-1).cpu().numpy()]
                carry = next_carry
                carry.halted.fill_(False)
                for _ in range(1, num_steps):
                    carry, outputs = model(carry, batch)
                    carry.halted.fill_(False)
                    predictions.append(torch.argmax(outputs["logits"], dim=-1).cpu().numpy())
                for step, step_predictions in enumerate(predictions):
                    for i in range(current_bs):
                        mask = masks[i]
                        all_accuracies[start_idx + i, step] = float(
                            mask.any() and np.array_equal(step_predictions[i][mask], batch_labels[i][mask])
                        )

        all_h[start_idx:end_idx] = pooled_h.cpu().numpy().astype(np.float16)
        all_l[start_idx:end_idx] = pooled_l.cpu().numpy().astype(np.float16)

        del batch, carry, next_carry, outputs, stack_h, stack_l, pooled_h, pooled_l
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if end_idx % args.save_every < args.batch_size or end_idx == num_samples:
            print(f"\n[Incremental Save] Saving {end_idx}/{num_samples} to {args.out_file}...")
            save_latents(args.out_file, end_idx, all_h, all_l, all_accuracies, args, config)

    print(f"\nDone. Final save to {args.out_file}...")
    save_latents(args.out_file, num_samples, all_h, all_l, all_accuracies, args, config)
    print("Save complete.")


if __name__ == "__main__":
    main()
