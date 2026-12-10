# Commit Early, Refine Later? Probing Recursive Reasoning in TRM

**Deniz Karakus, Joseph Cotnareanu, and Mark Coates**

Accepted to the NeurIPS 2026 Workshop on Neural Network Artifacts as a New Data Modality. [Paper on OpenReview](https://openreview.net/forum?id=Lo3Z1zqUhL) · [Workshop](https://artifactsasdata.org/)

This repository contains the code for probing Tiny Recursive Models on ARC-AGI-1 and Sudoku Extreme. We ask how early the model's hidden states predict whether it will eventually solve a puzzle, and what later recursion adds.

## Install

From the repository root, use Python 3.10 or later.

```bash
python -m pip install -e ".[experiments]"
```

To match the paper's GPU setup, install a CUDA-enabled PyTorch build for your system and use a GPU with bfloat16 support. Check GPU access with `python -c "import torch; print(torch.cuda.is_available())"`. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

## Run the main experiments

### Train and evaluate a solvability probe

The commands below fetch the prepared ARC split and latents from a data directory or HTTPS URL, then run the first-outer-step MLP-112 probe.

```bash
trm-probes data fetch --task arc --profile outer-first --source /path/to/prepared/data
trm-probes probe --task arc --view first --model mlp112
```

Use `--task sudoku` for Sudoku Extreme. If the prepared files are already on disk, pass their data directory to `probe --data-root`. The run writes held-out AUROC, accuracy at a probability threshold of 0.5, and validation-selected checkpoints to `runs/probes/`.

### Generate Figure 1

```bash
trm-probes reproduce fig-1 --results /path/to/experiment/results
```

This reads the per-seed metrics and writes the conditional information plots and their underlying values to `runs/fig-1/`. Plotting from existing metrics runs on CPU. The guide lists the inputs for rerunning the analysis from latents and maps the paper's tables and appendix figures to their commands. [Reproduction guide](RESULTS.md)

## Data and checkpoints

Use `data fetch` to download the public benchmark files and frozen TRM weights. Replace `arc` with `sudoku` for Sudoku Extreme.

```bash
trm-probes data fetch --task arc --kind raw
trm-probes data fetch --task arc --kind checkpoint
```

The public files go into `data/raw/` and `checkpoints/`. Exact comparison to the paper uses the prepared splits and latent caches listed in the asset manifest. The prepared inputs and per-seed metrics are currently available from the research workspace and still need a public download location. [Asset manifest](config/assets.json) · [Data preparation and latent collection](RESULTS.md#prepare-data-and-collect-latents)

## Citation

```bibtex
@misc{karakus2026commitearly,
  title = {Commit Early, Refine Later? Probing Recursive Reasoning in {TRM}},
  author = {Karakus, Deniz and Cotnareanu, Joseph and Coates, Mark},
  year = {2026},
  howpublished = {NeurIPS 2026 Workshop on Neural Network Artifacts as a New Data Modality},
  url = {https://openreview.net/forum?id=Lo3Z1zqUhL}
}
```

## Acknowledgments

The experiments use the Tiny Recursive Models implementation and frozen checkpoints from the alphaXiv reproduction. The inference code carries the upstream license in `src/trm/`. [TRM implementation](https://github.com/SamsungSAILMontreal/TinyRecursiveModels) · [alphaXiv reproduction](https://github.com/alphaXiv/TinyRecursiveModels) · [Upstream license](src/trm/LICENSE)
