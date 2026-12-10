# Results and reproduction

`trm-probes reproduce NAME` generates the named figure. The commands below generate the measurements for the manuscript tables. Run `trm-probes analyze NAME --help` for input and output options.

| Manuscript result | Command or procedure |
| --- | --- |
| `fig-1`, `conditional-information-results` | `reproduce fig-1 --results PATH`. The outputs include the four panels and numeric table values. Add `--from latents` to recompute the underlying measurements. ARC uses whole-task coding blocks and Sudoku uses row-level blocks. For epiplexity the plot subtracts the baseline from the conditional code's epiplexity. |
| `probe-results`, `arc-probe-sweep`, `sudoku-probe-sweep` | `probe --task TASK --stream STREAM --view VIEW --model MODEL`. Sweep the configurations listed in the architecture table. |
| `latent-family-ablation` | Run the MLP-112 probes with `--feature zl` and `--feature zh` as well as the default `both`. |
| `appendix-dataset-counts`, `arc-augmentation-consistency` | Count example outcomes in the specified train and balanced held-out latent files. Use `analyze arc-augmentation` for consistency by base task. |
| `appendix-probe-architectures` | Architecture specifications for the `probe --model` presets. |
| `fig-arc-inner-pca`, `fig-sudoku-inner-pca` | `analyze inner-pca --latent-type H --npz-path PATH --out runs/inner-pca.png`. Use the balanced inner test latent file for the corresponding dataset. The three cycles share one PCA fit. |
| `baselines` | Run `analyze input-baselines` and `analyze decoded-baselines`. |
| `future-success` | Run `analyze input-baselines` to create the three held-out comparison runs, then pass that output via `analyze future-success --baseline-dir runs/input_difficulty_baselines_mlp112`. This analysis also runs the frozen-model halting head. |
| `arc-oscillation` | `analyze arc-oscillation`. Use the post-update outer states from the complete held-out pool. |
| `positive-control`, shuffled-state null control | `analyze epiplexity-controls --seeds 1337 1338 1339` from a workspace containing the prepared data and conditional-analysis results. |

## Inputs and reproducibility

- [config/assets.json](config/assets.json) identifies the prepared dataset and latent files by relative path and checksum. The large dataset arrays and generated latents still need a distribution location for a public release. The original benchmark links are in the README.
- The Figure 1 plot needs `conditional_gain_tables_3seed/predictive_information_per_seed.csv`, `arc/grouped_conditional_prequential_all_steps/per_seed_summary.csv`, and `conditional_prequential_epiplexity/per_seed_summary.csv` under the directory supplied with `--results`.
- A full Figure 1 rerun fits the conditional predictive probes and recomputes the conditional coding runs. It uses the archived matched baseline data for the coding comparisons. The grouped ARC baseline and independent endpoint can be rerun with `analyze arc-prequential-blocks` and `analyze arc-prequential-endpoint`. For the Sudoku baseline, use `analyze sudoku-prequential-baseline --tasks sudoku`.
- The main table uses one trained probe per condition. Multi-seed analyses use seeds 1337, 1338, and 1339. Figure 1 shades one sample standard deviation across those runs.

## Prepare data and collect latents

### Fetch the inputs

```bash
trm-probes data fetch --task arc --kind raw
trm-probes data fetch --task sudoku --kind raw
trm-probes data fetch --task arc --kind checkpoint
trm-probes data fetch --task sudoku --kind checkpoint
```

The ARC download includes the combined training, evaluation, and ConceptARC JSON files. The Sudoku download is the test CSV. The collectors use the frozen alphaXiv weights and accept a local file via `--checkpoint`. [ARC input files](https://github.com/SamsungSAILMontreal/TinyRecursiveModels/tree/main/kaggle/combined) · [Sudoku input files](https://huggingface.co/datasets/sapientinc/sudoku-extreme/tree/58942f96baeb572ca3127e2a9e9c70f330783d6b) · [ARC checkpoint](https://huggingface.co/alphaXiv/trm-model-arc-agi-1/tree/35086bafb9f8195459ccbba65d630b4ac94af1de) · [Sudoku checkpoint](https://huggingface.co/alphaXiv/trm-model-sudoku/tree/3b85a564b4396a717ff2bf31e972298075784017)

For prepared assets, `data fetch --task arc --profile outer-first --source PATH` accepts a local data directory or an HTTPS mirror with the same relative file layout. The other profiles are `partitions`, `outer-post`, `inner`, and `all`. Add `--check` to verify existing files against the manifest. Use `--data-root` on both `fetch` and `probe` to store assets outside `data/`.

### Build the benchmark arrays

```bash
trm-probes data build-arc --input-file-prefix data/raw/arc/arc-agi \
  --output-dir data/arc1concept-aug-1000 --subsets training evaluation concept \
  --test-set-name evaluation
trm-probes data build-sudoku --source-dir data/raw/sudoku --test-only \
  --output-dir data/sudoku-extreme-1k-aug-1000
```

`trm-probes data split-arc --source data/arc1concept-aug-1000/test` rebuilds the ARC probe partitions from the recorded base-task lists. Use the prepared probe partitions to preserve exact example membership and row order.

### Collect states and replay the held-out split

```bash
trm-probes data collect-outer --task arc \
  --data-dir data/arc1concept-aug-1000/probe_train_subset_128 \
  --latent-timing post --out-file runs/arc-train-post.npz
trm-probes data collect-inner --help
```

The first outer-state probe reads column 1 of the historical pre-update cache, which contains the state after the first update. Full and final outer probes read the post-update cache, where columns 0 and 15 contain the first and final updated states. Inner states are mean-pooled across grid and puzzle-token positions. The archived first-inner probe uses the first recorded update of each latent family. The manuscript describes cycle-end pairs that use the sixth, twelfth, and eighteenth `zL` updates. The preset keeps the archived indexing for the reported run.

Use `data balance --indices config/splits/arc-test-balanced-indices.npy` with the full ARC held-out latent file to replay the paper's balanced test set. Use the matching Sudoku indices for Sudoku. Keep the original row order in both cases.
