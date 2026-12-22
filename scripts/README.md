# `scripts/`

Scripts that turn benchmark outputs into paper figures, evaluations and media. Run them from the repository root, e.g.
`python scripts/figures/baseline_results_heatmap.py`. See also
[Reproducing the paper](https://ttomilin.github.io/COMRAD/training/reproducing/).

| I want to... | Folder |
|---|---|
| regenerate a paper figure | [`figures/`](figures) |
| evaluate trained checkpoints | [`evaluation/`](evaluation) |
| generate or render Armory Siege map variants | [`wad_variants/`](wad_variants) |
| record demo videos or heatmaps | [`recording/`](recording) |
| deploy to or submit a job on the cluster | [`hpc/`](hpc) |
| clean results or rebuild the docs images | [`maintenance/`](maintenance) |

## `figures/`

| Script | Purpose |
|---|---|
| `baseline_results_heatmap.py` | normalized scenario × algorithm heatmap |
| `policy_family_gap_figure.py` | gap between policy families |
| `agent_scaling_figure.py` | Armory Siege learning and throughput against the number of agents |
| `platform_chain_curriculum_protocol.py` | evaluates the Platform Chain curriculum checkpoints and plots the results |
| `curriculum_protocol_best_from_table.py` | redraws the best-checkpoint curriculum panel from the paper's table |
| `qmix_lr_sensitivity.py` | QMIX learning-rate study |
| `categories.py`, `categories_with_difficulty.py` | scenario taxonomy, without and with a difficulty row |
| `difficulty_axes_figure.py`, `difficulty_axes_figure_arrow.py` | difficulty axes, plain and with arrows |
| `scenario_overview_figure.py` | grid of scenario screenshots |
| `paper_tables.py` | not a command: shared parser for the paper's raw baseline table |

## `evaluation/`

| Script | Purpose |
|---|---|
| `heldout_wad_evaluation.py` | evaluates every policy on every held-out layout; also used by the studies in `experiments/` |
| `evaluate_armory_siege_difficulties.py` | evaluates Armory Siege checkpoints across difficulties |

## `wad_variants/`

| Script | Purpose |
|---|---|
| `make_doomgen_variants.py`, `make_doomgen_variants_2x3.py` | generate Armory Siege variants (4 maps, or the set for the 2×3 montage) |
| `render_doomgen_variant_images.py`, `render_doomgen_variant_images_2x3.py` | render the variants and a 2×2 or 2×3 montage |
| `wad2image/` | third-party WAD renderer used by the render scripts |

These need the separate `DoomGen/` environment, because `doomgen` is not a COMRAD dependency.

## `recording/`

| Script | Purpose |
|---|---|
| `record_demo_one.sh` | one IPPO demo video: `record_demo_one.sh <scenario> <experiment>` |
| `record_demo_multiple.sh` | runs `record_demo_one.sh` for a fixed list of scenarios |
| `record_demo_all_checkpoints.sh` | records all benchmark checkpoints except IDQN and VDN |
| `record_demo_all_checkpoints.sbatch` | the same as a SLURM job; submit it from the repository root |
| `record_ammo_carrier_nav_heatmaps.sh` | top-down navigation heatmaps for Ammo Carrier |

## `hpc/`

| Script | Purpose |
|---|---|
| `snellius_setup.sh` | first-time deployment to the cluster configured in `comrad/.env` (`--sync-only` skips the install) |
| `run_armory_siege.sh` | submits a QMIX training job on Armory Siege |

## `maintenance/`

| Script | Purpose |
|---|---|
| `anonymize_results.py` | makes paths in results repo-relative and masks logins and node names |
| `build_docs_assets.sh` | regenerates `docs/assets/`; needs macOS `sips` and `ffmpeg` |

Run `python scripts/maintenance/anonymize_results.py results/<dir>` before committing new artifacts;
`comrad/tests/test_repository_anonymized.py` fails on personal paths in any tracked file.
