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


def save_final(path, end_idx, final_h, final_l, velocity_h, velocity_l, accuracy, args, config):
    np.savez_compressed(
        path,
        final_latent_H=final_h[:end_idx],
        final_latent_L=final_l[:end_idx],
        final_velocity_H=velocity_h[:end_idx],
        final_velocity_L=velocity_l[:end_idx],
        final_accuracy=accuracy[:end_idx],
        task=np.array(args.task),
        pooling=np.array(args.pooling),
        latent_timing=np.array("post"),
        outer_step=np.array(config["halt_max_steps"], dtype=np.int32),
    )


def main():
    parser = argparse.ArgumentParser(description="Collect only the final post-update TRM latent state.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--task", choices=["arc", "sudoku"], default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--max-samples", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--pooling", choices=["mean"], default="mean")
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
    args = parser.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_file)), exist_ok=True)

    if args.task is None:
        args.task = infer_task(args.data_dir)

    metadata = read_metadata(args.data_dir)
    config = build_config(args, metadata)
    checkpoint = args.checkpoint or TASK_DEFAULTS[args.task]["checkpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Task: {args.task} | device: {device} | pooling: {args.pooling} | "
        f"final post-update step: {config['halt_max_steps']}"
    )

    model = TinyRecursiveReasoningModel_ACTV1(config).to(device)
    model.eval()
    load_model_checkpoint(model, checkpoint, device)

    inputs = np.load(os.path.join(args.data_dir, "all__inputs.npy"), mmap_mode="r")
    labels = np.load(os.path.join(args.data_dir, "all__labels.npy"), mmap_mode="r")
    puzzle_identifiers = np.load(os.path.join(args.data_dir, "all__puzzle_identifiers.npy"))
    puzzle_indices = np.load(os.path.join(args.data_dir, "all__puzzle_indices.npy"))
    num_samples = min(len(inputs), args.max_samples or len(inputs))
    hidden_dim = config["hidden_size"]
    print(f"Total samples: {num_samples}")

    final_h = np.zeros((num_samples, hidden_dim), dtype=np.float16)
    final_l = np.zeros((num_samples, hidden_dim), dtype=np.float16)
    velocity_h = np.zeros(num_samples, dtype=np.float32)
    velocity_l = np.zeros(num_samples, dtype=np.float32)
    accuracy = np.zeros(num_samples, dtype=np.float32)
    os.makedirs(os.path.dirname(args.out_file) or ".", exist_ok=True)

    start_point = 0
    if os.path.exists(args.out_file):
        try:
            with np.load(args.out_file) as saved:
                saved_task = str(saved["task"]) if "task" in saved else "arc"
                saved_pooling = str(saved["pooling"]) if "pooling" in saved else "mean"
                saved_step = int(saved["outer_step"]) if "outer_step" in saved else 16
                if (saved_task, saved_pooling, saved_step) != (
                    args.task,
                    args.pooling,
                    config["halt_max_steps"],
                ):
                    raise ValueError("existing output metadata does not match this run")
                start_point = len(saved["final_latent_H"])
                if start_point >= num_samples:
                    print(f"Final-state file is already complete: {start_point}/{num_samples}")
                    return
                if start_point > 0:
                    final_h[:start_point] = saved["final_latent_H"]
                    final_l[:start_point] = saved["final_latent_L"]
                    velocity_h[:start_point] = saved["final_velocity_H"]
                    velocity_l[:start_point] = saved["final_velocity_L"]
                    accuracy[:start_point] = saved["final_accuracy"]
            print(f"Resuming at sample {min(start_point, num_samples)}/{num_samples}")
        except Exception as exc:
            print(f"Could not resume {args.out_file}: {exc}. Starting from scratch.")
            start_point = 0

    sample_indices = np.arange(num_samples)
    sample_puzzle_rows = np.searchsorted(puzzle_indices, sample_indices, side="right") - 1
    sample_pids = puzzle_identifiers[sample_puzzle_rows]
    for start_idx in tqdm(range(start_point, num_samples, args.batch_size)):
        end_idx = min(start_idx + args.batch_size, num_samples)
        input_np = inputs[start_idx:end_idx].copy()
        label_np = labels[start_idx:end_idx].copy()
        batch = {
            "inputs": torch.from_numpy(input_np).long().to(device),
            "puzzle_identifiers": torch.from_numpy(sample_pids[start_idx:end_idx].copy()).long().to(device),
        }

        amp = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else nullcontext()
        )
        with torch.no_grad(), amp:
            carry = model.initial_carry(batch)
            carry.inner_carry.z_H = carry.inner_carry.z_H.to(device)
            carry.inner_carry.z_L = carry.inner_carry.z_L.to(device)
            carry.steps = carry.steps.to(device)
            carry.halted = carry.halted.to(device)
            carry.current_data = {key: value.to(device) for key, value in carry.current_data.items()}

            previous = None
            outputs = None
            for _ in range(config["halt_max_steps"]):
                previous = carry.inner_carry
                carry, outputs = model(carry, batch)
                carry.halted.fill_(False)

            assert previous is not None and outputs is not None
            current = carry.inner_carry
            stack_h = current.z_H.unsqueeze(1).float()
            stack_l = current.z_L.unsqueeze(1).float()
            pooled_h = pool_latent_stack(stack_h, args.pooling, input_np, config["puzzle_emb_len"]).squeeze(1)
            pooled_l = pool_latent_stack(stack_l, args.pooling, input_np, config["puzzle_emb_len"]).squeeze(1)
            final_h[start_idx:end_idx] = pooled_h.cpu().numpy().astype(np.float16)
            final_l[start_idx:end_idx] = pooled_l.cpu().numpy().astype(np.float16)
            velocity_h[start_idx:end_idx] = torch.norm(
                current.z_H.float() - previous.z_H.float(), p=2, dim=-1
            ).mean(dim=-1).cpu().numpy()
            velocity_l[start_idx:end_idx] = torch.norm(
                current.z_L.float() - previous.z_L.float(), p=2, dim=-1
            ).mean(dim=-1).cpu().numpy()

            predictions = torch.argmax(outputs["logits"], dim=-1).cpu().numpy()
            masks = label_np != 0
            accuracy[start_idx:end_idx] = np.array([
                float(mask.any() and np.array_equal(pred[mask], target[mask]))
                for pred, target, mask in zip(predictions, label_np, masks)
            ])

        del batch, carry, previous, outputs, stack_h, stack_l, pooled_h, pooled_l

        if end_idx % args.save_every < args.batch_size or end_idx == num_samples:
            print(f"Saving {end_idx}/{num_samples} to {args.out_file}")
            save_final(
                args.out_file, end_idx, final_h, final_l, velocity_h, velocity_l, accuracy, args, config
            )

    save_final(
        args.out_file, num_samples, final_h, final_l, velocity_h, velocity_l, accuracy, args, config
    )
    print("Final-state collection complete.")


if __name__ == "__main__":
    main()
