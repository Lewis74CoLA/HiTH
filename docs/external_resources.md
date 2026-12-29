# External resources

Use the [study and file guide](data_preparation.md) to identify data for each accession and check the provider's access and reuse terms. [NCBI policies](https://www.ncbi.nlm.nih.gov/home/about/policies/) distinguish third-party content. Keep all downloads, model files and donor registries outside the published tree. For restricted annotations or unpublished transforms request the matching version and permission from the originating authors. No download service for author-controlled files is assumed.

## What works locally

The CPU example, count-based training and prediction with supplied features, frozen summary plots and seven supplementary tables run without the optional files below. Section ordering and task membership require the original observation lists. The axes manifest contains feature indices and digests only. The original registered geometry is needed to replicate coordinate-sensitive preprocessing and full paper fits.

|Resource|Acquisition and local input|
|---|---|
|[CTransPath](https://github.com/Xiyue-Wang/TransPath)|Use the authors' CTransPath link and compatible checkpoint `ctranspath.pth`. Check weight terms separately from the source code.|
|[H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0)|Obtain the compatible PyTorch `pytorch_model.bin` under the model card terms. Record the exact revision and SHA256.|
|Images, matrices and scale factors|Stage accession-specific files per [registered inputs](registered_inputs.md). Pass a trusted weight path as argument three to `hith.extract`. Keep the image, weight and point digests written beside the features.|
|Comparator software|Install only the required dependencies in [benchmarks](benchmarks.md) at the [listed commits](../configs/upstream.tsv). Consult [notices](../THIRD_PARTY_NOTICES.md).|
|CODEX labels, profiles, reference and marker maps|Use the [supplementary input schema](supplementary.md) and the study release. Acquire any missing per-spot annotation join from the authors.|
|Original figure assets|Obtain the artwork and authorized source images separately. See [visualization](visualization.md).|

## Optional author resources

[File digests](../configs/optional_files.json) identify three independently staged groups. Preserve the listed paths under a trusted resource directory. For `registration` request the two manifest files encoding exact coordinate corrections and assay rules. For `hipi` and `ctpnet` request the study-specific Python adapters only if cleared for use. Official upstream checkouts alone do not supply these adapters. No adapter is required for comparisons of frozen scores.

```bash
python -m hith.resources registration /path/to/authorized/resources
python -m hith.resources registration /path/to/authorized/resources --stage
```

Substitute `hipi` or `ctpnet` for the corresponding adapter. Reinstall with `python -m pip install .` after staging Python files. Verification checks every digest before any copy and refuses mismatched existing files. Staged files are excluded by the root ignore rules. Never publish a populated working directory. Use a clean candidate tree.

For personal data set `paper_rows` and `paper_registration` to false, supply your own coordinates and use `hith.workflow`. For registered data `paper_rows=true` can check retained order independently of exact geometric corrections where native coordinates are supported. `paper_registration=true` and `hith.paper` require the authorized files.
