# HiTH: Hierarchical Fusion of Transcriptomics and Histology for Spatial Protein Prediction

## Overview

HiTH estimates spatial protein abundance from RNA counts and registered tissue images. Each modality supplies a neural regressor and a scalable kernel ridge regressor. A fusion head learns how to combine their out-of-fold predictions. Measurement masks let sections contribute different antibody panels.

This repository accompanies *Spatial Protein Prediction via Hierarchical Fusion of Transcriptomics and Histology*.

## Installation

Use Python 3.11 on Linux. Run commands from the checkout root so that the configuration files and manifests are available.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install .
```

See [installation](docs/installation.md) for tested versions, analysis and image dependencies, and CUDA support for feature extraction and selected baselines. The reference fitting workflow runs on CPU.

## Quick Start

This synthetic example generates counts, simulated encoder features, a partially measured training panel and a separate query with reordered genes. It requires no patient data or pretrained weights. Use an unused `demo/` path.

```bash
python examples/paired.py demo
python -m hith.workflow train demo/source.npz demo/model.pt
python -m hith.workflow predict demo/query.npz demo/pred.npz --checkpoint demo/model.pt
python examples/evaluate.py demo/truth.npz demo/pred.npz
```

The last command reports the measured sample count, PCC, Spearman correlation, RMSE and MAE per protein. Synthetic scores test execution only.

## Data Preparation

Follow the [accession and preprocessing guide](docs/data_preparation.md) to register coordinates and prepare RNA and protein matrices. For your own data, set `paper_rows` and `paper_registration` to false. Extract three scales with each [image encoder](docs/external_resources.md), join features by observation ID and check the [input schema](docs/training.md). Use globally unique observation keys.

## Training

With authorized paired measurements and a completed section configuration that points to your embeddings, run

```bash
python -m hith.datasets train.json train.npz
python -m hith.workflow train train.npz model.pt
```

Use training rows only. The [training guide](docs/training.md) explains spatial cross-fitting, model selection and refitting.

## Inference

Set `"query": true` in the query configuration. Load only trusted checkpoints.

```bash
python -m hith.datasets query.json query.npz
python -m hith.workflow predict query.npz predictions.npz --checkpoint model.pt
```

The [prediction archive](docs/inference.md) contains observation keys, protein names and a matrix of predictions on the assay scale.

## Reproducing the Paper

To recalculate task means and rankings and generate analytical plots and Tables S1–S7 from **frozen study summaries**, run

```bash
python -m pip install '.[analysis]'
python -m analysis.benchmark examples outputs/summary.tsv
python -m visualization.results outputs/summary.tsv examples outputs/results.pdf
python -m visualization.comparisons examples outputs/comparisons.pdf
python -m analysis.supplementary_tables --config configs/supplementary_tables.json --output outputs/tables
```

| Goal | Guide |
|---|---|
| Reconstruct splits and fit individual tasks from authorized inputs | [Registered inputs](docs/registered_inputs.md) and [task reconstruction](docs/reproduction.md) |
| Compare modalities, components, scales, encoders and target transforms | [Experiments](docs/experiments.md) |
| Evaluate transfer, measurement assistance and unmeasured proteins | [Transfer and endpoints](docs/analysis.md) |
| Recompute donor summaries for the 23 presumed and 19 documented donors | [Cohort inputs and resampling](docs/analysis.md) |
| Locate Fig. 1–5, Fig. S1–S3 and Tables S1–S7 | [Figures](docs/visualization.md) and [supplementary analyses](docs/supplementary.md) |

## Baselines

The [benchmark guide](docs/benchmarks.md) covers seven RNA and four image methods. The main analysis counts 1,036 scheduled tasks across 63 sections. The image comparison uses 541 tasks across 41 sections in four datasets. Methods differ in training membership, domain pooling and validation. Read the [comparison design](docs/comparisons.md) before interpreting the estimates.

## Evaluation

For existing aligned predictions and independent labels use `python examples/evaluate.py truth.npz predictions.npz`. For multiple methods use [matched scoring](docs/reproduction.md). The set of eligible observations and proteins depends on the comparison. Compute relative error reductions before rounding.

## Repository Structure

| Path | Contents |
|---|---|
| `hith/` | Input processing, models, prediction and scoring |
| `configs/`, `manifests/` | Study settings, assay axes and split plans |
| `benchmarks/`, `experiments/` | Comparators and additional experiments |
| `analysis/`, `visualization/` | Statistics, tables and figures |
| `examples/`, `scripts/`, `tests/` | Synthetic inputs, frozen summaries, preparation and checks |
| `docs/`, `requirements/` | Workflows and dependencies |

## Data and Model Availability

Raw measurements, images, trained weights, private registries and publication artwork are distributed separately by their respective providers where available. Exact registered fits and the HIPI and cTP-net adapters require [additional authorized files](docs/external_resources.md). Access to those files depends on the rights holders. The checkout alone supports the synthetic workflow and summary-based analyses.

## Citation

Please cite *Spatial Protein Prediction via Hierarchical Fusion of Transcriptomics and Histology* and credit the original datasets and methods you use.

## License and Third-Party Resources

No project-wide license is specified. Contact the rights holders for reuse permissions. Consult [third-party notices](THIRD_PARTY_NOTICES.md) for software, data and model terms.
