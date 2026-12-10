"""Plot the four conditional-information panels with three-seed sample-SD bands."""

import csv
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


matplotlib.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
})

SEEDS = (1337, 1338, 1339)
PANELS = (
    ("a", "arc", "predictive", "#d94841", "s"),
    ("b", "sudoku", "predictive", "#d94841", "s"),
    ("c", "arc", "epiplexity", "#2563eb", "o"),
    ("d", "sudoku", "epiplexity", "#2563eb", "o"),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def aggregate(rows, task, quantity, source_path):
    output = []
    for step in range(2, 17):
        selected = sorted((row for row in rows if row["dataset"] == task
                           and int(row["step_t_index"]) == step and int(row["seed"]) in SEEDS),
                          key=lambda row: int(row["seed"]))
        if [int(row["seed"]) for row in selected] != list(SEEDS):
            raise ValueError(f"Expected exactly three paired seeds: {task}, {quantity}, t={step}")
        if quantity == "predictive":
            values = np.asarray([float(row["C1_bits_per_example"]) - float(row["C1t_bits_per_example"])
                                 for row in selected])
            saved = [float(row["delta_I_bits_per_example"]) for row in selected]
        else:
            # Current paper convention: pair minus baseline, opposite to saved delta_S.
            values = np.asarray([(float(row["h1_ht_S_preq_bits"]) - float(row["h1_S_preq_bits"]))
                                 / int(row["num_examples"]) for row in selected])
            saved = [-float(row["delta_S_preq_bits_per_example"]) for row in selected]
        np.testing.assert_allclose(values, saved, atol=1e-12, rtol=0)
        mean, std = float(values.mean()), float(values.std(ddof=1))
        output.append({"dataset": task, "quantity": quantity, "outer_step": step,
                       "mean_bits_per_example": mean, "sample_sd_bits_per_example": std,
                       "band_lower": mean - std, "band_upper": mean + std,
                       "per_seed": dict(zip(map(str, SEEDS), values.tolist())),
                       "source": source_path.as_posix()})
    return output


def draw(ax, rows, color, marker):
    steps = np.asarray([row["outer_step"] for row in rows])
    means = np.asarray([row["mean_bits_per_example"] for row in rows])
    deviations = np.asarray([row["sample_sd_bits_per_example"] for row in rows])
    ax.axhline(0.0, color="#657184", linestyle="--", linewidth=0.8)
    ax.fill_between(steps, means - deviations, means + deviations,
                    color=color, alpha=0.18, linewidth=0, zorder=1)
    ax.plot(steps, means, color=color, marker=marker, linewidth=1.5, markersize=3.5, zorder=2)
    ax.set_xticks(np.arange(2, 17, 2))
    ax.set_xlabel("Outer step t")
    ax.set_ylabel("Gain (bits/ex.)")
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    low, high = min(float((means - deviations).min()), 0), max(float((means + deviations).max()), 0)
    padding = max((high - low) * 0.07, 1e-8)
    ax.set_ylim(low - padding, high + padding)
    assert ax.get_ylim()[0] < (means - deviations).min()
    assert ax.get_ylim()[1] > (means + deviations).max()


def render(predictive, epiplexity, output):
    output.mkdir(parents=True, exist_ok=True)
    sources = [predictive, *epiplexity.values()]
    before = {path.as_posix(): digest(path) for path in sources}
    predictive_rows = read_csv(predictive)
    rows = {}
    for task in ("arc", "sudoku"):
        rows[(task, "predictive")] = aggregate(predictive_rows, task, "predictive", predictive)
        source = epiplexity[task]
        rows[(task, "epiplexity")] = aggregate(read_csv(source), task, "epiplexity", source)
    outputs = []
    for letter, task, quantity, color, marker in PANELS:
        label = "ARC" if task == "arc" else "Sudoku"
        stem = f"({letter})_{label}_conditional_{'predictive_information' if quantity == 'predictive' else 'epiplexity'}_gain"
        fig, ax = plt.subplots(figsize=(2.4, 1.4), constrained_layout=True)
        draw(ax, rows[(task, quantity)], color, marker)
        for extension in ("pdf", "png"):
            path = output / f"{stem}.{extension}"
            fig.savefig(path, dpi=300)
            outputs.append(path.as_posix())
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 4.5))
    for ax, (letter, task, quantity, color, marker) in zip(axes.flat, PANELS):
        draw(ax, rows[(task, quantity)], color, marker)
        ax.set_title(f"({letter}) {'ARC' if task == 'arc' else 'Sudoku'}", fontsize=10)
    handles = [Line2D([0], [0], color="#d94841", marker="s", linewidth=1.5, markersize=3.5),
               Line2D([0], [0], color="#2563eb", marker="o", linewidth=1.5, markersize=3.5),
               Patch(facecolor="#777777", alpha=0.18, edgecolor="none")]
    labels = ["Predictive information gain", "Epiplexity gain", "+/-1 seed SD"]
    fig.legend(handles, labels,
               loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    for extension in ("pdf", "png"):
        path = output / f"conditional_information_3seed_sd.{extension}"
        fig.savefig(path, dpi=300)
        outputs.append(path.as_posix())
    plt.close(fig)
    legend_figure = plt.figure(figsize=(6.0, 0.4))
    legend_figure.legend(handles, labels, loc="center", ncol=3, frameon=False, fontsize=8)
    legend_file = output / "conditional_information_shared_legend.pdf"
    legend_figure.savefig(legend_file)
    plt.close(legend_figure)
    outputs.append(legend_file.as_posix())
    flattened = [row for key in rows for row in rows[key]]
    metadata = {"seeds": list(SEEDS), "shade": "mean +/-1 sample SD across seeds, ddof=1; NOT SEM or a confidence interval",
                "epiplexity_definition": "S_preq(S|z1,zt) - S_preq(S|z1)",
                "predictive_definition": "C(S|z1) - C(S|z1,zt), evaluated on the held-out test set",
                "units": "bits per example", "source_sha256": before, "outputs": outputs,
                "plotted_values": flattened}
    (output / "plotted_values.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    with (output / "plotted_values.csv").open("w", encoding="utf-8", newline="") as file:
        fields = [key for key in flattened[0] if key != "per_seed"]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flattened)
    for path in sources:
        assert digest(path) == before[path.as_posix()]
    print(f"Saved four panels and a combined preview under {output}")
    for key, values in rows.items():
        low = min(row["band_lower"] for row in values)
        high = max(row["band_upper"] for row in values)
        print(f"{key}: band spans {low:.6f} to {high:.6f} bits/example")
    return rows
