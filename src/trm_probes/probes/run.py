"""Train and score a probe on the shared validation and held-out splits."""

import json
from pathlib import Path


DATASETS = {
    "arc": ("arc1concept-aug-1000", "probe_train_subset_128", "probe_test_subset_128"),
    "sudoku": ("sudoku-extreme-1k-aug-1000", "probe_train_from_test_20000", "probe_test_from_test_20000"),
}

TRANSFORMERS = {
    "transformer-small": (128, 1, 4),
    "transformer-default": (256, 2, 8),
    "transformer-wide": (512, 2, 8),
    "transformer-large": (512, 4, 8),
}


def add_arguments(parser):
    parser.add_argument("--task", choices=DATASETS, required=True)
    parser.add_argument("--stream", choices=["outer", "inner"], default="outer")
    parser.add_argument("--view", choices=["first", "final", "full"], default="first")
    parser.add_argument("--model", choices=["logistic", "mlp112", "mlp-large", *TRANSFORMERS], default="mlp112")
    parser.add_argument("--feature", choices=["both", "zl", "zh"], default="both")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--out", type=Path)


def latent_labels(path, stream, timing):
    import numpy as np
    from numpy.lib.format import read_array_header_1_0, read_array_header_2_0, read_magic
    from zipfile import ZipFile

    with np.load(path, allow_pickle=False) as arrays:
        outcomes = arrays["raw_accuracies"]
        if outcomes.ndim != 2 or outcomes.shape[1] != 16 or not np.isin(outcomes, (0, 1)).all():
            raise ValueError(f"{path} must contain binary exact-match outcomes for 16 outer steps")
        if timing is not None:
            actual = str(arrays["latent_timing"]) if "latent_timing" in arrays else "pre"
            if actual != timing:
                raise ValueError(f"{path} has {actual}-update latents, expected {timing}-update latents")
    steps = (16, 16) if stream == "outer" else (18, 3)
    with ZipFile(path) as archive:
        for family, count in zip(("L", "H"), steps):
            with archive.open(f"raw_latents_{family}.npy") as member:
                version = read_magic(member)
                read_header = read_array_header_1_0 if version == (1, 0) else read_array_header_2_0
                shape, _, _ = read_header(member)
            if shape != (len(outcomes), count, 512):
                raise ValueError(f"Unexpected z{family} shape {shape} in {path}")
    return outcomes.max(axis=1).astype(np.int64)


def prepare_split(args, train_dir, test_dir, train_npz, test_npz, timing):
    import numpy as np
    from sklearn.model_selection import GroupShuffleSplit

    from trm_probes.data.groups import load_task_ids

    train_labels = latent_labels(train_npz, args.stream, timing)
    test_labels = latent_labels(test_npz, args.stream, timing)
    train_size = len(np.load(train_dir / "all__inputs.npy", mmap_mode="r"))
    test_size = len(np.load(test_dir / "all__inputs.npy", mmap_mode="r"))
    test_indices = np.load(train_dir.parent / "probe_test_balanced_indices.npy")
    if train_size != len(train_labels):
        raise ValueError("Training arrays and latents must cover the same rows")
    if (test_indices.shape != test_labels.shape or len(test_indices) == 0
            or test_indices.dtype.kind not in "iu" or test_indices.min() < 0
            or test_indices.max() >= test_size or len(np.unique(test_indices)) != len(test_indices)
            or test_labels.sum() * 2 != len(test_labels)):
        raise ValueError("Held-out latents must match a balanced subset with valid unique indices")
    groups = load_task_ids(train_dir, train_size, require_base_ids=args.task == "arc")
    if args.task == "arc":
        test_groups = load_task_ids(test_dir, test_size, require_base_ids=True)
        overlap = np.intersect1d(groups, test_groups)
        if overlap.size:
            raise ValueError(f"ARC probe train and test sets share {len(overlap)} base tasks")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=args.seed)
    train_idx, val_idx = next(splitter.split(train_labels, groups=groups))
    if any(len(np.unique(train_labels[rows])) != 2 for rows in (train_idx, val_idx)):
        raise ValueError("Training and validation folds must each contain both labels")
    return train_idx, val_idx


def run(args, run_module):
    import numpy as np

    if args.epochs < 1:
        raise ValueError("--epochs must be positive")
    dataset, train_name, test_name = DATASETS[args.task]
    data = args.data_root.resolve() / dataset
    train_dir = data / train_name
    test_dir = data / test_name

    model_options = ["--seed", args.seed, "--feature-source", args.feature]
    if args.model in TRANSFORMERS:
        if args.view != "full" or args.feature != "both":
            raise ValueError("The released transformer sweeps use full trajectories and both latent families")
        model_dim, layers, heads = TRANSFORMERS[args.model]
        model_options += ["--model-type", "transformer", "--d-model", model_dim, "--num-layers", layers, "--nhead", heads]
    elif args.model == "logistic":
        model_options += ["--model-type", "logistic"]
    else:
        width = "112" if args.model == "mlp112" else "512,256"
        model_options += ["--model-type", "mlp", "--mlp-hidden-dims", width]

    if args.stream == "inner":
        train_npz = data / "probe_train_inner_latents.npz"
        test_npz = data / "probe_test_inner_balanced_latents.npz"
        timing = None
        if args.view != "full":
            zl_step, zh_step = (0, 0) if args.view == "first" else (17, 2)
            model_options += ["--step-only", zl_step, "--zh-step-only", zh_step]
    else:
        timing = "pre" if args.view == "first" else "post"
        suffix = "" if timing == "pre" else "_post"
        train_npz = data / f"probe_train_latents{suffix}.npz"
        test_npz = data / f"probe_test_balanced_latents{suffix}.npz"
        if args.view != "full":
            model_options += ["--step-only", 1 if args.view == "first" else 15]

    train_idx, val_idx = prepare_split(args, train_dir, test_dir, train_npz, test_npz, timing)
    name = f"{args.task}-{args.stream}-{args.view}-{args.model}-{args.feature}-{args.seed}"
    output = (args.out or Path("runs/probes") / name).resolve()
    if output.is_relative_to(Path("results").resolve()):
        raise ValueError("Choose an output directory outside the saved results directory.")
    output.mkdir(parents=True, exist_ok=False)
    split = output / "split.npz"
    np.savez(split, train_idx=train_idx, val_idx=val_idx)
    checkpoint = output / "probe"
    configuration = {
        "task": args.task, "stream": args.stream, "view": args.view, "model": args.model,
        "feature": args.feature, "seed": args.seed, "timing": timing, "epochs": args.epochs,
        "train_latents": str(train_npz), "test_latents": str(test_npz), "model_options": model_options,
        "checkpoint_metric": "validation_accuracy_at_0.5",
    }
    (output / "config.json").write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
    common = ["--split-indices", split, *model_options]
    run_module(
        "trm_probes.probes.train",
        "--data-dir", train_dir, "--npz-path", train_npz, "--epochs", args.epochs,
        "--ckpt-prefix", checkpoint, *common,
    )
    run_module(
        "trm_probes.probes.evaluate",
        "--train-dir", train_dir, "--test-dir", test_dir, "--train-npz", train_npz, "--test-npz", test_npz,
        "--model-path", output / "probe_acc.pt", "--metrics-json", output / "metrics.json", "--no-plots", *common,
    )
