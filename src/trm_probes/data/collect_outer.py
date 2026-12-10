import argparse
import gc
import json
import os
from contextlib import nullcontext

import numpy as np
import torch
from tqdm import tqdm


from trm.models.architectures.trm import TinyRecursiveReasoningModel_ACTV1


TASK_DEFAULTS = {
    "arc": {
        "checkpoint": "alphaXiv/trm-model-arc-agi-1/step_259320_arc_ag1_attn_type_h3l4",
        "seq_len": 900,
        "vocab_size": 12,
        "num_puzzle_identifiers": 876406,
        "L_cycles": 6,
    },
    "sudoku": {
        "checkpoint": "alphaXiv/trm-model-sudoku/step_32550_sudoku_50k_epoch_attn_type",
        "seq_len": 81,
        "vocab_size": 11,
        "num_puzzle_identifiers": 1,
        "L_cycles": 6,
    },
}


def infer_task(data_dir):
    normalized = data_dir.replace("\\", "/").lower()
    if "sudoku" in normalized:
        return "sudoku"
    return "arc"


def read_metadata(data_dir):
    path = os.path.join(data_dir, "dataset.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def resolve_checkpoint(checkpoint):
    if checkpoint is None:
        return None
    if os.path.exists(checkpoint):
        return checkpoint
    if "/" not in checkpoint:
        return checkpoint

    from huggingface_hub import hf_hub_download

    parts = checkpoint.split("/", 2)
    if len(parts) != 3:
        return checkpoint
    repo_id = f"{parts[0]}/{parts[1]}"
    filename = parts[2]
    revisions = {
        "alphaXiv/trm-model-arc-agi-1": "35086bafb9f8195459ccbba65d630b4ac94af1de",
        "alphaXiv/trm-model-sudoku": "3b85a564b4396a717ff2bf31e972298075784017",
    }
    local = os.path.join("checkpoints", filename)
    if any(checkpoint == config["checkpoint"] for config in TASK_DEFAULTS.values()) and os.path.isfile(local):
        return local
    print(f"Downloading checkpoint from Hugging Face: repo={repo_id}, file={filename}")
    return hf_hub_download(repo_id=repo_id, filename=filename, revision=revisions.get(repo_id))


def strip_checkpoint_prefixes(state_dict):
    if "model" in state_dict and isinstance(state_dict["model"], dict):
        state_dict = state_dict["model"]

    prefixes = ("module.", "_orig_mod.", "_orig._mod.", "model.")
    cleaned = {}
    for key, value in state_dict.items():
        while isinstance(key, str) and any(key.startswith(prefix) for prefix in prefixes):
            for prefix in prefixes:
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    break
        cleaned[key] = value
    return cleaned


def load_model_checkpoint(model, checkpoint, device):
    checkpoint = resolve_checkpoint(checkpoint)
    if checkpoint is None:
        raise ValueError("No checkpoint was provided. Pass --checkpoint for this dataset.")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    print(f"Loading checkpoint from {checkpoint}...")
    state_dict = torch.load(checkpoint, map_location=device)
    state_dict = strip_checkpoint_prefixes(state_dict)

    puzzle_emb_name = "inner.puzzle_emb.weights"
    if puzzle_emb_name in state_dict:
        expected = model.puzzle_emb.weights.shape
        found = state_dict[puzzle_emb_name].shape
        if found != expected:
            print(f"Resetting puzzle embedding shape from {found} to {expected}")
            state_dict[puzzle_emb_name] = state_dict[puzzle_emb_name].mean(dim=0, keepdim=True).expand(expected).contiguous()

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Missing checkpoint keys: {len(missing)}")
    if unexpected:
        print(f"Unexpected checkpoint keys: {len(unexpected)}")
    print("Checkpoint loaded.")


def build_config(args, metadata):
    task_defaults = TASK_DEFAULTS[args.task]
    return {
        "num_puzzle_identifiers": args.num_puzzle_identifiers or metadata.get("num_puzzle_identifiers") or task_defaults["num_puzzle_identifiers"],
        "batch_size": args.batch_size,
        "seq_len": args.seq_len or metadata.get("seq_len") or task_defaults["seq_len"],
        "vocab_size": args.vocab_size or metadata.get("vocab_size") or task_defaults["vocab_size"],
        "H_cycles": args.H_cycles,
        "L_cycles": args.L_cycles or task_defaults["L_cycles"],
        "H_layers": args.H_layers,
        "L_layers": args.L_layers,
        "hidden_size": args.hidden_size,
        "expansion": args.expansion,
        "num_heads": args.num_heads,
        "pos_encodings": args.pos_encodings,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "halt_max_steps": args.halt_max_steps,
        "halt_exploration_prob": 0.0,
        "forward_dtype": args.forward_dtype,
        "mlp_t": args.mlp_t,
        "puzzle_emb_ndim": args.hidden_size,
        "puzzle_emb_len": args.puzzle_emb_len,
        "no_ACT_continue": True,
    }


MAZE_START_ID = 3
MAZE_GOAL_ID = 4


def pool_latent_stack(stack, pooling, batch_inputs, puzzle_emb_len):
    return stack.mean(dim=2)


def save_latents(
    path,
    end_idx,
    latents_H,
    latents_L,
    velocities_H,
    velocities_L,
    accuracies,
    pooling,
    latent_timing,
):
    np.savez_compressed(
        path,
        raw_latents_H=latents_H[:end_idx],
        raw_latents_L=latents_L[:end_idx],
        raw_velocities_H=velocities_H[:end_idx],
        raw_velocities_L=velocities_L[:end_idx],
        raw_accuracies=accuracies[:end_idx],
        pooling=np.array(pooling),
        latent_timing=np.array(latent_timing),
        outer_step_numbers=np.arange(latents_H.shape[1], dtype=np.int32) + (latent_timing == "post"),
    )


def main():
    parser = argparse.ArgumentParser(description="Collect pooled TRM latent trajectories for probe training.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--task", choices=["arc", "sudoku"], default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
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
    parser.add_argument("--pos-encodings", type=str, default="rope")
    parser.add_argument("--forward-dtype", type=str, default="float32")
    parser.add_argument("--puzzle-emb-len", type=int, default=16)
    parser.add_argument("--mlp-t", action="store_true")
    parser.add_argument(
        "--pooling",
        choices=["mean"],
        default="mean",
        help="Mean-pool all grid and puzzle-token positions.",
    )
    parser.add_argument(
        "--latent-timing",
        choices=["pre", "post"],
        default="pre",
        help="Collect each carry before or after its outer-step model update. 'post' includes the final updated carry.",
    )
    args = parser.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_file)), exist_ok=True)

    if args.task is None:
        args.task = infer_task(args.data_dir)
    metadata = read_metadata(args.data_dir)
    config_dict = build_config(args, metadata)
    checkpoint = args.checkpoint or TASK_DEFAULTS[args.task]["checkpoint"]

    print(f"Task: {args.task}")
    print(f"Config: seq_len={config_dict['seq_len']}, vocab_size={config_dict['vocab_size']}, "
          f"L_cycles={config_dict['L_cycles']}, halt_max_steps={config_dict['halt_max_steps']}")
    print(f"Pooling: {args.pooling}")
    print(f"Latent timing: {args.latent_timing}-update")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = TinyRecursiveReasoningModel_ACTV1(config_dict).to(device)
    model.eval()
    load_model_checkpoint(model, checkpoint, device)

    print(f"Loading data from {args.data_dir}...")
    inputs = np.load(os.path.join(args.data_dir, "all__inputs.npy"), mmap_mode="r")
    labels = np.load(os.path.join(args.data_dir, "all__labels.npy"), mmap_mode="r")
    puzzle_identifiers = np.load(os.path.join(args.data_dir, "all__puzzle_identifiers.npy"))
    puzzle_indices = np.load(os.path.join(args.data_dir, "all__puzzle_indices.npy"))

    num_samples = inputs.shape[0]
    num_steps = config_dict["halt_max_steps"]
    hidden_dim = config_dict["hidden_size"]
    print(f"Total samples: {num_samples}")

    all_latents_H = np.zeros((num_samples, num_steps, hidden_dim), dtype=np.float16)
    all_latents_L = np.zeros((num_samples, num_steps, hidden_dim), dtype=np.float16)
    all_velocities_H = np.zeros((num_samples, num_steps - 1), dtype=np.float32)
    all_velocities_L = np.zeros((num_samples, num_steps - 1), dtype=np.float32)
    all_accuracies = np.zeros((num_samples, num_steps), dtype=np.float32)

    start_point = 0
    if os.path.exists(args.out_file):
        try:
            print(f"Found existing output file {args.out_file}. Attempting to resume...")
            saved_data = np.load(args.out_file)
            saved_pooling = str(saved_data["pooling"]) if "pooling" in saved_data else "mean"
            saved_timing = str(saved_data["latent_timing"]) if "latent_timing" in saved_data else "pre"
            if saved_pooling != args.pooling:
                raise ValueError(f"existing file uses pooling={saved_pooling}, requested pooling={args.pooling}")
            if saved_timing != args.latent_timing:
                raise ValueError(
                    f"existing file uses latent_timing={saved_timing}, requested latent_timing={args.latent_timing}"
                )
            start_point = saved_data["raw_latents_H"].shape[0]
            if start_point >= num_samples:
                print("All samples already processed.")
                start_point = num_samples
            elif start_point > 0:
                print(f"Resuming from sample {start_point}/{num_samples}.")
                all_latents_H[:start_point] = saved_data["raw_latents_H"]
                all_latents_L[:start_point] = saved_data["raw_latents_L"]
                all_velocities_H[:start_point] = saved_data["raw_velocities_H"]
                all_velocities_L[:start_point] = saved_data["raw_velocities_L"]
                all_accuracies[:start_point] = saved_data["raw_accuracies"]
        except Exception as exc:
            print(f"Failed to resume from {args.out_file}: {exc}. Starting from scratch.")
            start_point = 0

    sample_indices = np.arange(num_samples)
    sample_pids_k = np.searchsorted(puzzle_indices, sample_indices, side="right") - 1
    sample_pids_final = puzzle_identifiers[sample_pids_k]

    pbar = tqdm(range(start_point, num_samples, args.batch_size))

    for start_idx in pbar:
        end_idx = min(start_idx + args.batch_size, num_samples)
        current_bs = end_idx - start_idx

        batch_input_np = inputs[start_idx:end_idx].copy()
        batch_label_np = labels[start_idx:end_idx].copy()
        batch_pids_np = sample_pids_final[start_idx:end_idx].copy()

        batch = {
            "inputs": torch.from_numpy(batch_input_np).to(torch.long).to(device),
            "puzzle_identifiers": torch.from_numpy(batch_pids_np).to(torch.long).to(device),
        }

        b_zs_H, b_zs_L, b_preds = [], [], []
        b_accs = [[] for _ in range(current_bs)]
        masks = batch_label_np != 0

        amp_context = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
        with torch.no_grad(), amp_context:
            carry = model.initial_carry(batch)
            carry.inner_carry.z_H = carry.inner_carry.z_H.to(device)
            carry.inner_carry.z_L = carry.inner_carry.z_L.to(device)
            carry.steps = carry.steps.to(device)
            carry.halted = carry.halted.to(device)
            carry.current_data = {k: v.to(device) for k, v in carry.current_data.items()}

            current_inner_carry = model.inner.reset_carry(carry.halted, carry.inner_carry)

            for _step in range(num_steps):
                if args.latent_timing == "pre":
                    b_zs_H.append(current_inner_carry.z_H)
                    b_zs_L.append(current_inner_carry.z_L)
                next_carry, outputs = model(carry, batch)
                if args.latent_timing == "post":
                    b_zs_H.append(next_carry.inner_carry.z_H)
                    b_zs_L.append(next_carry.inner_carry.z_L)
                b_preds.append(torch.argmax(outputs["logits"], dim=-1))
                carry = next_carry
                carry.halted.fill_(False)
                current_inner_carry = carry.inner_carry

        stack_preds = torch.stack(b_preds, dim=0).cpu().numpy()
        for step in range(num_steps):
            for i in range(current_bs):
                sample_mask = masks[i]
                if sample_mask.sum() > 0:
                    is_correct = np.array_equal(stack_preds[step, i][sample_mask], batch_label_np[i][sample_mask])
                    b_accs[i].append(1.0 if is_correct else 0.0)
                else:
                    b_accs[i].append(0.0)

        stack_H = torch.stack(b_zs_H, dim=0).transpose(0, 1).float()
        stack_L = torch.stack(b_zs_L, dim=0).transpose(0, 1).float()
        diffs_H = stack_H[:, 1:, :, :] - stack_H[:, :-1, :, :]
        diffs_L = stack_L[:, 1:, :, :] - stack_L[:, :-1, :, :]
        norms_H = torch.norm(diffs_H, p=2, dim=-1).mean(dim=-1).cpu().numpy()
        norms_L = torch.norm(diffs_L, p=2, dim=-1).mean(dim=-1).cpu().numpy()

        pooled_H = pool_latent_stack(stack_H, args.pooling, batch_input_np, config_dict["puzzle_emb_len"])
        pooled_L = pool_latent_stack(stack_L, args.pooling, batch_input_np, config_dict["puzzle_emb_len"])
        all_latents_H[start_idx:end_idx] = pooled_H.cpu().numpy().astype(np.float16)
        all_latents_L[start_idx:end_idx] = pooled_L.cpu().numpy().astype(np.float16)
        all_velocities_H[start_idx:end_idx] = norms_H.reshape(current_bs, -1)
        all_velocities_L[start_idx:end_idx] = norms_L.reshape(current_bs, -1)
        all_accuracies[start_idx:end_idx] = np.array(b_accs, dtype=np.float32)

        del batch, b_zs_H, b_zs_L, b_preds, b_accs
        del stack_H, stack_L, diffs_H, diffs_L, pooled_H, pooled_L
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if end_idx % args.save_every < args.batch_size or end_idx == num_samples:
            print(f"\n[Incremental Save] Saving {end_idx}/{num_samples} to {args.out_file}...")
            save_latents(
                args.out_file,
                end_idx,
                all_latents_H,
                all_latents_L,
                all_velocities_H,
                all_velocities_L,
                all_accuracies,
                args.pooling,
                args.latent_timing,
            )

    print(f"\nDone. Final save to {args.out_file}...")
    save_latents(
        args.out_file,
        num_samples,
        all_latents_H,
        all_latents_L,
        all_velocities_H,
        all_velocities_L,
        all_accuracies,
        args.pooling,
        args.latent_timing,
    )
    print("Save complete.")


if __name__ == "__main__":
    main()
