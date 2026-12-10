"""Command-line entry points for the TRM probe experiments."""

import argparse
from pathlib import Path
import subprocess
import sys


ANALYSES = {
    "arc-augmentation": "arc_outcomes",
    "arc-oscillation": "arc_oscillation",
    "arc-prequential-blocks": "arc_blocks",
    "arc-prequential-endpoint": "arc_endpoint",
    "arc-prequential": "arc_prequential",
    "conditional-predictive": "conditional_predictive",
    "sudoku-prequential": "sudoku_prequential",
    "sudoku-prequential-baseline": "prequential_baseline",
    "epiplexity-controls": "epiplexity_controls",
    "input-baselines": "input_baselines",
    "decoded-baselines": "decoded_baselines",
    "future-success": "future_success",
    "inner-pca": "inner_pca",
}

DATA_COMMANDS = {
    "fetch": "trm_probes.data.fetch",
    "build-arc": "trm.data.build_arc_dataset",
    "build-sudoku": "trm.data.build_sudoku_dataset",
    "split-arc": "trm_probes.data.split_arc",
    "split": "trm_probes.data.split_dataset",
    "subset": "trm_probes.data.subset",
    "balance": "trm_probes.data.balance",
    "collect-outer": "trm_probes.data.collect_outer",
    "collect-inner": "trm_probes.data.collect_inner",
    "collect-final": "trm_probes.data.collect_final",
    "assemble": "trm_probes.data.assemble",
}

FIGURE_INPUTS = {
    "predictive": "conditional_gain_tables_3seed/predictive_information_per_seed.csv",
    "arc": "arc/grouped_conditional_prequential_all_steps/per_seed_summary.csv",
    "sudoku": "conditional_prequential_epiplexity/per_seed_summary.csv",
}

PCA_FIGURES = {
    "fig-arc-inner-pca": "arc1concept-aug-1000",
    "fig-sudoku-inner-pca": "sudoku-extreme-1k-aug-1000",
}


def run_module(module, *arguments, cwd=None):
    subprocess.run(
        [sys.executable, "-m", module, *map(str, arguments)],
        cwd=cwd,
        check=True,
    )


def recompute_figure(results, output, workspace):
    predictive = output / "predictive"
    arc = output / "arc-prequential"
    sudoku = output / "sudoku-prequential"
    run_module(
        "trm_probes.analysis.conditional_predictive",
        "--epiplexity-per-seed", results / FIGURE_INPUTS["sudoku"],
        "--output-dir", predictive, cwd=workspace,
    )
    run_module(
        "trm_probes.analysis.arc_prequential",
        "--npz-path", workspace / "data/arc1concept-aug-1000/probe_train_latents_post.npz",
        "--data-dir", workspace / "data/arc1concept-aug-1000/probe_train_subset_128",
        "--sensitivity-dir", results / "arc/grouped_prequential_sensitivity",
        "--endpoint-dir", results / "arc/grouped_conditional_prequential_t16",
        "--predictive-csv", predictive / "conditional_predictive_information_gain.csv",
        "--output-dir", arc, "--resume", cwd=workspace,
    )
    run_module(
        "trm_probes.analysis.sudoku_prequential",
        "--tasks", "sudoku", "--post-update", "--steps", *range(2, 17),
        "--baseline-dir", results / "prequential_mlp112_balanced_fixed20",
        "--heldout-dir", results / "conditional_solvability_information",
        "--output-dir", sudoku, cwd=workspace,
    )
    return {
        "predictive": predictive / "predictive_information_per_seed.csv",
        "arc": arc / "per_seed_summary.csv",
        "sudoku": sudoku / "per_seed_summary.csv",
    }


def reproduce(args, parser):
    results = args.results.resolve()
    workspace = args.workspace.resolve()
    output = (args.out or (Path("runs") / args.target)).resolve()
    if output.is_relative_to(results):
        parser.error("Choose an output directory outside the input results directory.")

    if args.target in PCA_FIGURES:
        if args.source == "saved-metrics":
            parser.error("The inner PCA figures are generated from latents.")
        latents = workspace / "data" / PCA_FIGURES[args.target] / "probe_test_inner_balanced_latents.npz"
        if not latents.is_file():
            parser.error(f"Inner PCA input is missing: {latents}")
        output.mkdir(parents=True, exist_ok=True)
        run_module("trm_probes.analysis.inner_pca", "--latent-type", "H",
                   "--npz-path", latents, "--out", output / "inner-pca.png")
        return

    if not results.is_dir():
        parser.error(f"Supply the existing experiment results with --results: {results}")
    from trm_probes.analysis.conditional_figure import render

    inputs = (recompute_figure(results, output, workspace)
              if args.source == "latents"
              else {name: results / path for name, path in FIGURE_INPUTS.items()})
    render(inputs["predictive"], {task: inputs[task] for task in ("arc", "sudoku")}, output)


def main():
    parser = argparse.ArgumentParser(prog="trm-probes", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    saved = commands.add_parser("reproduce", help="Generate a manuscript figure")
    saved.add_argument("target", choices=["fig-1", *PCA_FIGURES])
    saved.add_argument("--from", dest="source", choices=["saved-metrics", "latents"])
    saved.add_argument("--results", type=Path, default=Path("results"), help="Existing metrics and baseline outputs")
    saved.add_argument("--workspace", type=Path, default=Path("."), help="Directory containing data/ for latent-based runs")
    saved.add_argument("--out", type=Path)

    from trm_probes.probes.run import add_arguments

    add_arguments(commands.add_parser("probe", help="Train and evaluate a solvability probe"))
    for name, description, modules in (
        ("analyze", "Run an analysis or control from experiment inputs", ANALYSES),
        ("data", "Prepare probe datasets or extract frozen TRM latents", DATA_COMMANDS),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("name", choices=modules)
        command.add_argument("arguments", nargs=argparse.REMAINDER, help="Run NAME --help for its options")

    args = parser.parse_args()
    try:
        if args.command == "reproduce":
            reproduce(args, parser)
        elif args.command == "probe":
            from trm_probes.probes.run import run

            run(args, run_module)
        elif args.command == "analyze":
            run_module("trm_probes.analysis." + ANALYSES[args.name], *args.arguments)
        elif args.command == "data":
            run_module(DATA_COMMANDS[args.name], *args.arguments)
    except (OSError, ValueError) as error:
        parser.exit(1, f"trm-probes: {error}\n")
    except subprocess.CalledProcessError as error:
        parser.exit(error.returncode)
