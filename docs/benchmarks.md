# Comparators

The HIPI and cTP-net commands require separately cleared [optional adapters](external_resources.md) before installation. Other methods have their own upstream dependencies. All main RNA profiles cover 948 regular human, 12 human tissue-holdout and 76 mouse tasks, totaling 7,252 method-task settings.

The [upstream manifest](../configs/upstream.tsv) lists repositories and exact revisions exercised by the adapters. Read their terms first. Install this project and the images and analysis extras. Use separate processes for methods that register conflicting top-level modules. Additional Python packages are listed in `requirements/benchmarks.txt`. Install the relevant upstream requirements for each environment. No patch to an upstream checkout is required for the short tests.

```bash
mkdir -p upstream
tail -n +2 configs/upstream.tsv | while read -r name url rev; do
  git clone "$url" "upstream/$name" && git -C "upstream/$name" checkout --detach "$rev" || exit 1
done
export HITH_BASELINES="$PWD/upstream"
python -m pip install -r requirements/benchmarks.txt
```

## RNA

```bash
python examples/comparator.py input.npz
for model in dgat sclinear dpas_graph scipenn nichetrans stprotein; do
  python -m benchmarks.rna.run "$model" input.npz "$model.npz" --checkpoint "$model.pt" --smoke --scale zscore
done
```

Supply raw counts, genes, registered coordinates, keys, section, domain, proteins, y and Boolean mask as in [training](training.md), plus roles with train, validation and test. The example uses synthetic labels. `--smoke` shortens iterative fitting. Omit it for the adapter defaults. `--scale zscore` selects training-only standardization. H1 fits training-domain statistics. Inverse transformation precedes evaluation. Outputs include test predictions, support and per-protein scores. For a common comparison recompute scores with `hith.comparison.records`. The saved estimator parameters need the matching input preprocessing and target state for reuse.

| Method | Implementation and departures |
|---|---|
| DGAT | Upstream encoder and decoders. Spatial and RNA edges stay within section. Target supervision is restricted to training nodes. Attention heads can be accumulated sequentially. |
| [scLinear](https://github.com/DanHanh/scLinear) | Independent Python linear fit with reduced RNA features. Closed form, no epoch selection. The upstream R package is a reference only. |
| DPAS-Graph | Upstream model with section-aware graph construction, explicit masks and validation. Checkpointing variants are separate modules. |
| [cTP-net](https://github.com/zhouzilu/cTPnet) | Local dense multi-branch implementation with protein-specific outputs and masked supervision. No external pretrained transfer model. |
| sciPENN | Imports network and loss components. Uses assigned folds and training-only statistics instead of upstream split generation. |
| NicheTrans | Upstream architecture adapted to RNA-only input. No histology. |
| STProtein | External model and local split, graph and masked-target handling. |

For each iterative adapter review `DEFAULT_CONFIG` and the validation code in `benchmarks/rna/adapters/`. The abbreviated runs check execution and do not reproduce the paper scores.

## Histology

Use registered x,y in the source image and an independently verified physical scale in micrometers per pixel. The example generates random targets for a software check. Set MPP to the correct value. Each row has paths, coordinates, mpp, keys, section, domain, proteins (panel axis), y, mask and roles.

```bash
python examples/image_comparator.py image.png section.points.tsv "$MPP" images.npz
python -m benchmarks.histology.run hipi images.npz hipi.npz hipi.pt --weight HIPI_model.ckpt --smoke
python -m benchmarks.histology.run miphei images.npz miphei.npz miphei.pt --weight pytorch_model.bin --smoke
python -m benchmarks.histology.run histoplexer images.npz histoplexer.npz histoplexer.pt --smoke
python -m benchmarks.histology.run hist2prot images.npz hist2prot.npz hist2prot.pt --organization --smoke
```

- HIPI uses the HIPI checkpoint from its repository, a frozen DINO ViT-S/8 and a new spot MLP. The 128.1885 µm field is resized to 256. Smoke mode skips RandStainNA.
- MIPHEI-ViT uses [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) with low-rank adaptation. It uses 112 µm to 224 and a 55 µm footprint. Run in a separate environment with torch 2.10, timm 1.0.15 and segmentation-models-pytorch 0.4.0 and upstream dependencies.
- HistoPlexer-SpotWS trains a multiscale U-Net from scratch with EMA, 256 µm to 1024 and aggregated spot supervision.
- [Hist2Prot](https://github.com/Jsf826/Hist2Prot)-SpotWS uses a local randomly initialized CNN with a trainable 4 × 4 graph. The 128.1885 µm field is resized to 96. The organization input is a proxy.

Pass `--upstream PATH` to change the dependency directory. The default target is H1. `--target adapted` needs an externally prepared adapted matrix, inverse_scale and inverse_shift on the same axes. A validation checkpoint is selected before evaluating test rows. The short checks cover a training batch, validation and test output. Full schedules, native sensitivity analyses, original JPEG caches and historical performance remain unverified for these runners. Preserve the historical model-specific RGB conversion and padding when comparing frozen predictions.

For cTP-net use the same RNA command with method `ctpnet` after staging its adapter.

## Historical settings

For the main RNA comparison use training-only z-scores. Select a task configuration with `--paper-unit A0_16564ff15d30d4 --scale zscore`. The profile selects the adapter and hyperparameters. It does not select the observations. Use the corresponding signed split, count features, mask and panel. The z-score bank contains seven configurations per task. H1 sensitivity profiles are available only for tasks with an explicit specification. Missing combinations raise a key error. Generic example runs without a unit use the adapter defaults.

For image runs use H1 for the primary analysis and adapted for sensitivity. Supply `--source-group` for HistoPlexer. Use `--organization` for the Hist2Prot auxiliary variant and `--small-batch` only for its batch-size fallback. For the historical HIPI schedule provide adapted labels even when requesting H1. The heads share augmented features and a patience counter, with separate losses. Only the requested head is exported. Without adapted labels H1 runs alone. Use GSE322883 in the first domain column for its 255-pixel override. Worker-specific augmentation streams, mixed precision and the exact bytes of decoded slide and JPEG inputs can affect equivalence. Preserve archived crops and preprocessing when available.

The nominal 128 µm fields for HIPI and Hist2Prot-SpotWS use 128.1885 µm before source pixel rounding (see [reproduction settings](../configs/paper_reproduction.json)). The GSE322883 HIPI source crop is 255 pixels. Network input widths are 256 and 96 pixels respectively.

## Selecting a paper run

Follow [membership reconstruction](reproduction.md) and [comparison design](comparisons.md) before assembling the input NPZ. For RNA, map outer T, V and E to train, validation and test. For image methods use the independent image role table. Training and prediction run in one command. For example, after staging the correct arrays in the working directory, run

```bash
python -m benchmarks.rna.run dgat rna_task.npz dgat_test.npz --checkpoint dgat.pt --paper-unit A0_16564ff15d30d4 --scale zscore
python -m benchmarks.histology.run hist2prot image_task.npz hist2prot_test.npz hist2prot.pt --organization --target H1
```

The outputs carry ordered test keys and proteins, predictions, measurement support and scores. Apply the common comparison mask before comparing methods. Record input digests, dependency revisions and numeric settings. The examples above depend on the indicated method resources. The synthetic checks use only scLinear and Hist2Prot-SpotWS. See [third-party notices](../THIRD_PARTY_NOTICES.md) for all eleven projects and their terms.
