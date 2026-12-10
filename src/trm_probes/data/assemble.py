"""Replace a legacy initial state with the separately collected final state."""

import argparse
import hashlib
import os

import numpy as np


def row_digest(h_row, l_row, accuracy_row):
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(h_row).tobytes())
    digest.update(np.ascontiguousarray(l_row).tobytes())
    digest.update(np.ascontiguousarray(accuracy_row).tobytes())
    return digest.digest()


def subset_indices(source, subset):
    buckets = {}
    for index in range(len(source["raw_accuracies"])):
        key = row_digest(
            source["raw_latents_H"][index],
            source["raw_latents_L"][index],
            source["raw_accuracies"][index],
        )
        buckets.setdefault(key, []).append(index)

    selected = []
    offsets = {}
    for index in range(len(subset["raw_accuracies"])):
        key = row_digest(
            subset["raw_latents_H"][index],
            subset["raw_latents_L"][index],
            subset["raw_accuracies"][index],
        )
        candidates = buckets.get(key)
        if not candidates:
            raise ValueError(f"Balanced row {index} was not found in the legacy source")
        offset = offsets.get(key, 0)
        if offset >= len(candidates):
            raise ValueError(f"Balanced row {index} has no unused matching source row")
        selected.append(candidates[offset])
        offsets[key] = offset + 1
    selected = np.asarray(selected, dtype=np.int64)
    if np.any(selected[1:] <= selected[:-1]):
        raise ValueError("Balanced reference is not an ordered subset of the source file")
    return selected


def assemble(legacy, final):
    legacy_h = legacy["raw_latents_H"]
    legacy_l = legacy["raw_latents_L"]
    final_h = final["final_latent_H"]
    final_l = final["final_latent_L"]
    if legacy_h.shape[0] != final_h.shape[0] or legacy_l.shape[0] != final_l.shape[0]:
        raise ValueError("Legacy trajectory and final-state sample counts differ")
    if legacy_h.shape[1] != 16 or legacy_l.shape[1] != 16:
        raise ValueError(f"Expected 16-state legacy trajectories, got {legacy_h.shape} and {legacy_l.shape}")
    if "final_accuracy" in final and not np.array_equal(
        legacy["raw_accuracies"][:, -1].astype(np.float32), final["final_accuracy"].astype(np.float32)
    ):
        mismatches = np.count_nonzero(
            legacy["raw_accuracies"][:, -1].astype(np.float32) != final["final_accuracy"].astype(np.float32)
        )
        raise ValueError(f"Final prediction labels disagree for {mismatches} samples")

    result = {
        "raw_latents_H": np.concatenate([legacy_h[:, 1:, :], final_h[:, None, :]], axis=1),
        "raw_latents_L": np.concatenate([legacy_l[:, 1:, :], final_l[:, None, :]], axis=1),
        "raw_accuracies": legacy["raw_accuracies"],
        "pooling": np.array(str(final["pooling"]) if "pooling" in final else "mean"),
        "latent_timing": np.array("post"),
        "outer_step_numbers": np.arange(1, 17, dtype=np.int32),
        "assembled_from_legacy_pre": np.array(True),
    }
    if "raw_velocities_H" in legacy and "final_velocity_H" in final:
        result["raw_velocities_H"] = np.concatenate(
            [legacy["raw_velocities_H"][:, 1:], final["final_velocity_H"][:, None]], axis=1
        )
        result["raw_velocities_L"] = np.concatenate(
            [legacy["raw_velocities_L"][:, 1:], final["final_velocity_L"][:, None]], axis=1
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-npz", required=True)
    parser.add_argument("--final-npz", required=True)
    parser.add_argument("--out-npz", required=True)
    parser.add_argument("--balanced-reference")
    parser.add_argument("--balanced-out")
    parser.add_argument("--selected-indices-out")
    parser.add_argument("--reuse-out", action="store_true")
    args = parser.parse_args()
    if bool(args.balanced_reference) != bool(args.balanced_out):
        parser.error("--balanced-reference and --balanced-out must be supplied together")

    print(f"Loading legacy trajectories: {args.legacy_npz}")
    with np.load(args.legacy_npz) as legacy_file:
        legacy = {key: legacy_file[key] for key in legacy_file.files}
    if args.reuse_out and os.path.exists(args.out_npz):
        with np.load(args.out_npz) as post_file:
            post = {key: post_file[key] for key in post_file.files}
        expected_shape = legacy["raw_latents_H"].shape
        if post["raw_latents_H"].shape != expected_shape or str(post.get("latent_timing")) != "post":
            raise ValueError(f"Existing --out-npz is not a compatible post-update trajectory: {args.out_npz}")
        print(f"Reusing post-update trajectory {post['raw_latents_H'].shape} from {args.out_npz}")
    else:
        with np.load(args.final_npz) as final_file:
            final = {key: final_file[key] for key in final_file.files}
        post = assemble(legacy, final)
        os.makedirs(os.path.dirname(args.out_npz) or ".", exist_ok=True)
        np.savez_compressed(args.out_npz, **post)
        print(f"Saved post-update trajectory {post['raw_latents_H'].shape} to {args.out_npz}")

    if args.balanced_reference:
        print(f"Recovering exact balanced membership from {args.balanced_reference}")
        with np.load(args.balanced_reference) as balanced_file:
            balanced = {key: balanced_file[key] for key in balanced_file.files}
        selected = subset_indices(legacy, balanced)
        source_count = len(post["raw_accuracies"])
        balanced_post = {}
        for key, value in post.items():
            array = np.asarray(value)
            if array.shape == () or array.shape[0] != source_count:
                balanced_post[key] = value
            else:
                balanced_post[key] = value[selected]
        np.savez_compressed(args.balanced_out, **balanced_post)
        if args.selected_indices_out:
            np.save(args.selected_indices_out, selected)
        labels = balanced_post["raw_accuracies"].max(axis=1).astype(np.int64)
        print(
            f"Saved exact balanced post-update subset to {args.balanced_out}: "
            f"N={len(labels)}, positive={int(labels.sum())}, negative={int((1-labels).sum())}"
        )


if __name__ == "__main__":
    main()
