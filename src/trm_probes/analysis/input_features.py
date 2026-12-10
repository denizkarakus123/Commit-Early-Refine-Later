"""Input-only features for ARC/Sudoku; no solution arrays are accepted here."""

import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label as connected_components


def example_puzzle_ids(data_dir, num_examples):
    indices = np.load(data_dir / "all__puzzle_indices.npy")
    identifiers = np.load(data_dir / "all__puzzle_identifiers.npy")
    if int(indices[-1]) != num_examples:
        raise ValueError("Puzzle boundaries and input row counts differ")
    return identifiers[np.searchsorted(indices, np.arange(num_examples), side="right") - 1]


def frozen_embedding_features(inputs, puzzle_ids, state, puzzle_emb_len=16):
    token_weights = state["inner.embed_tokens.embedding_weight"].to(torch.bfloat16)
    puzzle_weights = state["inner.puzzle_emb.weights"]
    if "inner.embed_pos.embedding_weight" in state:
        raise ValueError("These checkpoints use RoPE; learned-position embeddings need a different extraction")
    dimension = token_weights.shape[1]
    if puzzle_weights.shape[1] != dimension or puzzle_emb_len < 1:
        raise ValueError("Unexpected puzzle embedding shape")
    if puzzle_ids.min() < 0 or puzzle_ids.max() >= puzzle_weights.shape[0]:
        raise ValueError("Input puzzle IDs are outside the original checkpoint table")
    scale = math.sqrt(dimension)
    scaled_tokens = (token_weights * scale).float().numpy()
    counts = np.stack([(inputs == token).sum(axis=1) for token in range(len(token_weights))], axis=1)
    token_mean = (counts.astype(np.float32) @ scaled_tokens) / inputs.shape[1]
    puzzle = (puzzle_weights[torch.from_numpy(puzzle_ids.astype(np.int64))].to(torch.bfloat16) * scale).float().numpy()
    combined_mean = (token_mean * inputs.shape[1] + puzzle) / (inputs.shape[1] + puzzle_emb_len)
    initial = torch.cat([state["inner.L_init"].float(), state["inner.H_init"].float()]).numpy()

    # Compare the fast histogram calculation against the model's actual encoder.
    from trm.models.architectures.trm import TinyRecursiveReasoningModel_ACTV1_Inner

    sample = torch.from_numpy(inputs[:4].astype(np.int64))
    sample_ids = torch.from_numpy(puzzle_ids[:4].astype(np.int64))
    holder = SimpleNamespace(
        config=SimpleNamespace(puzzle_emb_ndim=dimension, hidden_size=dimension, pos_encodings="rope"),
        puzzle_emb_len=puzzle_emb_len, embed_scale=scale,
        embed_tokens=lambda tokens: F.embedding(tokens.long(), token_weights),
        puzzle_emb=lambda identifiers: puzzle_weights[identifiers].to(torch.bfloat16),
    )
    with torch.no_grad():
        encoded = TinyRecursiveReasoningModel_ACTV1_Inner._input_embeddings(holder, sample, sample_ids).float()
    discrepancy = float(np.max(np.abs(encoded.mean(dim=1).numpy() - combined_mean[:len(sample)])))
    if discrepancy > 1e-5:
        raise ValueError(f"Frozen input mean differs from the actual model encoder: {discrepancy}")
    return {
        "token_embedding_mean": token_mean.astype(np.float32),
        "puzzle_embedding_mean": (puzzle / puzzle_emb_len).astype(np.float32),
        "pre_recursion_input_mean": combined_mean.astype(np.float32),
    }, initial, discrepancy


def arc_difficulty_features(inputs):
    names = ["height", "width", "area", "aspect_ratio", "num_colors", "color_entropy", "dominant_fraction",
             "black_fraction", "foreground_fraction", "square", "horizontal_symmetry", "vertical_symmetry",
             "neighbor_agreement", "foreground_components", "largest_component_fraction",
             "mean_component_fraction", "component_size_cv", "row_foreground_std", "column_foreground_std"]
    names += [f"color_{color}_fraction" for color in range(10)]
    rows = []
    for encoded in inputs:
        image = encoded.reshape(30, 30)
        locations = np.argwhere(image >= 2)
        if not len(locations):
            raise ValueError("ARC input has no grid cells")
        lower, upper = locations.min(axis=0), locations.max(axis=0) + 1
        grid = image[lower[0]:upper[0], lower[1]:upper[1]].astype(np.int32) - 2
        if np.any((grid < 0) | (grid > 9)):
            raise ValueError("Input is not a rectangular ARC grid")
        height, width = grid.shape
        frequencies = np.bincount(grid.ravel(), minlength=10).astype(np.float64) / grid.size
        present = frequencies > 0
        background = int(frequencies.argmax())
        foreground = grid != background
        sizes = []
        for color in np.flatnonzero(present):
            if color == background:
                continue
            objects, count = connected_components(grid == color)
            if count:
                sizes.extend(np.bincount(objects.ravel())[1:].tolist())
        sizes = np.asarray(sizes, dtype=float)
        agreement = []
        if width > 1:
            agreement.append(float((grid[:, 1:] == grid[:, :-1]).mean()))
        if height > 1:
            agreement.append(float((grid[1:] == grid[:-1]).mean()))
        rows.append([
            height, width, grid.size, height / width, int(present.sum()),
            float(-(frequencies[present] * np.log2(frequencies[present])).sum()),
            frequencies.max(), frequencies[0], foreground.mean(), float(height == width),
            (grid == np.fliplr(grid)).mean(), (grid == np.flipud(grid)).mean(),
            float(np.mean(agreement)) if agreement else 1.0, len(sizes),
            sizes.max() / grid.size if len(sizes) else 0,
            sizes.mean() / grid.size if len(sizes) else 0,
            sizes.std() / sizes.mean() if len(sizes) else 0,
            foreground.mean(axis=1).std(), foreground.mean(axis=0).std(), *frequencies,
        ])
    return np.asarray(rows, dtype=np.float32), names


def sudoku_difficulty_features(inputs):
    boards = inputs.astype(np.int16).reshape(-1, 9, 9) - 1
    if np.any((boards < 0) | (boards > 9)):
        raise ValueError("Invalid Sudoku token IDs")
    given = boards > 0
    empty = ~given
    n_empty = empty.sum(axis=(1, 2))
    digits = boards[:, :, :, None] == np.arange(1, 10)[None, None, None, :]
    row_present = digits.any(axis=2)
    col_present = digits.any(axis=1)
    box_present = digits.reshape(-1, 3, 3, 3, 3, 9).any(axis=(2, 4))
    box_present = np.repeat(np.repeat(box_present, 3, axis=1), 3, axis=2)
    allowed = ~row_present[:, :, None, :] & ~col_present[:, None, :, :] & ~box_present
    allowed &= empty[:, :, :, None]
    candidates = allowed.sum(axis=3)
    columns = {}
    def add(name, values):
        columns[name] = np.asarray(values, dtype=np.float32)
    add("clue_count", given.sum(axis=(1, 2)))
    add("clue_fraction", given.mean(axis=(1, 2)))
    add("distinct_digits", digits.any(axis=(1, 2)).sum(axis=1))
    for unit, counts in (
        ("row", given.sum(axis=2)), ("column", given.sum(axis=1)),
        ("box", given.reshape(-1, 3, 3, 3, 3).sum(axis=(2, 4)).reshape(-1, 9)),
    ):
        for statistic in ("min", "max", "mean", "std"):
            add(f"{unit}_clues_{statistic}", getattr(counts, statistic)(axis=1))
    denominator = np.maximum(n_empty, 1)
    mean = candidates.sum(axis=(1, 2)) / denominator
    variance = ((candidates - mean[:, None, None]) ** 2 * empty).sum(axis=(1, 2)) / denominator
    add("candidate_count_mean", mean)
    add("candidate_count_std", np.sqrt(variance))
    add("candidate_count_min", np.where(n_empty > 0, np.where(empty, candidates, 10).min(axis=(1, 2)), 0))
    add("candidate_count_max", candidates.max(axis=(1, 2)))
    add("candidate_log_search_space", (np.log2(np.maximum(candidates, 1)) * empty).sum(axis=(1, 2)))
    add("naked_single_count", (candidates == 1).sum(axis=(1, 2)))
    for name, counts in (
        ("row", allowed.sum(axis=2)), ("column", allowed.sum(axis=1)),
        ("box", allowed.reshape(-1, 3, 3, 3, 3, 9).sum(axis=(2, 4)).reshape(-1, 9, 9)),
    ):
        add(f"{name}_hidden_single_unit_digit_count", (counts == 1).sum(axis=(1, 2)))
    for value in range(10):
        add(f"candidate_count_{value}_fraction", ((candidates == value) & empty).sum(axis=(1, 2)) / denominator)
    for digit in range(9):
        add(f"digit_{digit+1}_fraction", digits[:, :, :, digit].mean(axis=(1, 2)))
    names = list(columns)
    return np.column_stack([columns[name] for name in names]), names


def difficulty_features(task, inputs):
    features, names = arc_difficulty_features(inputs) if task == "arc" else sudoku_difficulty_features(inputs)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite input-only difficulty descriptors")
    return features, names


def self_test():
    torch.manual_seed(1)
    state = {"inner.embed_tokens.embedding_weight": torch.randn(12,512),
             "inner.puzzle_emb.weights": torch.randn(2,512),
             "inner.L_init": torch.randn(512), "inner.H_init": torch.randn(512)}
    embedded, initial, error = frozen_embedding_features(np.array([[0,2,3,3],[2,4,0,0]],dtype=np.uint8),
                                                       np.array([0,1]),state)
    assert initial.shape == (1024,) and error < 1e-5
    assert embedded["pre_recursion_input_mean"].shape == (2,512)
    encoded = np.zeros((1, 30, 30), dtype=np.uint8)
    encoded[0, :2, :3] = np.array([[2, 3, 3], [2, 2, 3]])
    features, names = arc_difficulty_features(encoded.reshape(1, -1))
    assert features[0, names.index("area")] == 6
    assert features[0, names.index("num_colors")] == 2
    blank = np.ones((1, 81), dtype=np.uint8)
    features, names = sudoku_difficulty_features(blank)
    assert features[0, names.index("clue_count")] == 0
    assert features[0, names.index("candidate_count_mean")] == 9
    single = blank.copy()
    single[0, 0] = 2
    features, names = sudoku_difficulty_features(single)
    assert features[0, names.index("clue_count")] == 1
    assert np.isclose(features[0, names.index("candidate_count_mean")], (20*8 + 60*9)/80)
    print("PASS: frozen input encoder equivalence; ARC geometry/color features; Sudoku clues/candidates and peer constraints")
