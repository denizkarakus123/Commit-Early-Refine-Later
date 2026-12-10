import numpy as np


def paired_balanced_order(labels, seed):
    rng = np.random.default_rng(seed)
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    rng.shuffle(positives)
    rng.shuffle(negatives)
    if len(positives) != len(negatives):
        raise ValueError("Balanced ordering requires equal class counts")

    order = np.empty(len(labels), dtype=np.int64)
    if seed % 2:
        order[0::2] = positives
        order[1::2] = negatives
    else:
        order[0::2] = negatives
        order[1::2] = positives
    return order


def load_balanced_pool(npz_path, balance_seed):
    with np.load(npz_path) as data:
        labels = data["raw_accuracies"].max(axis=1).astype(np.float32)
        positive_indices = np.flatnonzero(labels == 1)
        negative_indices = np.flatnonzero(labels == 0)
        class_size = min(len(positive_indices), len(negative_indices))
        rng = np.random.default_rng(balance_seed)
        positive_indices = rng.choice(positive_indices, size=class_size, replace=False)
        negative_indices = rng.choice(negative_indices, size=class_size, replace=False)
        selected = np.concatenate([positive_indices, negative_indices])

        zl = data["raw_latents_L"]
        zh = data["raw_latents_H"]
        if zl.shape[1] <= 15 or zh.shape[1] <= 15:
            raise ValueError(f"Expected steps 1 and 15 in zL={zl.shape}, zH={zh.shape}")
        step1 = np.concatenate([zl[selected, 1, :], zh[selected, 1, :]], axis=1).astype(np.float32)
        step15 = np.concatenate([zl[selected, 15, :], zh[selected, 15, :]], axis=1).astype(np.float32)
        selected_labels = labels[selected]

    return step1, step15, selected_labels
