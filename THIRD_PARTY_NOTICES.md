# Third-party notices

HiTH calls separately obtained software and uses study-specific interfaces. No upstream source tree, pretrained checkpoint, histology image or distribution license for those resources is provided here. Keep upstream notices and follow the terms for each revision and weight. Names identify their respective projects. See [acquisition](docs/external_resources.md).

|Project and source|Revision or reference|License evidence|Integration|
|---|---|---|---|
|[DGAT](https://github.com/osmanbeyoglulab/DGAT)|`b0128f342de70fa04546d27f9967eab1821f0933`|[No license found at this revision](https://github.com/osmanbeyoglulab/DGAT/tree/b0128f342de70fa04546d27f9967eab1821f0933)|External model module|
|[DPAS-Graph](https://github.com/xmy413/DPAS-Graph)|`c3f80676051af5aa15969c9726c6d8bdf6db12f8`|[MIT](https://github.com/xmy413/DPAS-Graph/blob/c3f80676051af5aa15969c9726c6d8bdf6db12f8/LICENSE)|External graph code|
|[HIPI](https://github.com/RonZeira/HIPI)|`1012aa37e3273115f8fdddbd534717404dbe6d37`|[CC BY-NC-SA 4.0](https://github.com/RonZeira/HIPI/blob/1012aa37e3273115f8fdddbd534717404dbe6d37/LICENSE.txt)|Optional local head and external checkpoint|
|[HistoPlexer](https://github.com/ratschlab/HistoPlexer)|`b378fc5ee764c231ab7c87064172a03afcb4678d`|[CC BY-NC-ND 4.0](https://github.com/ratschlab/HistoPlexer/blob/b378fc5ee764c231ab7c87064172a03afcb4678d/LICENSE)|External generator, local spot supervision|
|[MIPHEI-ViT](https://github.com/Sanofi-Public/MIPHEI-ViT)|`bf10ab14f372adb3c9e8c589a43a8b3398941bab`|[Sanofi non-commercial notice](https://github.com/Sanofi-Public/MIPHEI-ViT/blob/bf10ab14f372adb3c9e8c589a43a8b3398941bab/LICENSE)|External dependency, academic use restrictions|
|[NicheTrans](https://github.com/YSTLab/NicheTrans)|`7b9fcc1966c0fd25869d3f0f83bf53e779cb69c6`|[No license found at this revision](https://github.com/YSTLab/NicheTrans/tree/7b9fcc1966c0fd25869d3f0f83bf53e779cb69c6)|External library|
|[STProtein](https://github.com/zhaorui-bi/STProtein)|`d94baad81263b1266b429781ec0d4c1933d5c70b`|[GPL-3.0](https://github.com/zhaorui-bi/STProtein/blob/d94baad81263b1266b429781ec0d4c1933d5c70b/LICENSE)|External modules|
|[sciPENN](https://github.com/jlakkis/sciPENN)|`34afb2008a076e13c40965a76d3dd31d0c331652`|[MIT](https://github.com/jlakkis/sciPENN/blob/34afb2008a076e13c40965a76d3dd31d0c331652/LICENSE.rtf)|External library|
|[scLinear](https://github.com/DanHanh/scLinear)|`R 1.0.0 reference only`|[CC BY 4.0](https://github.com/DanHanh/scLinear)|Independent Python SVD and regression, different split and masks|
|[cTP-net](https://github.com/zhouzilu/cTPnet)|`independent adapter`|[GPL-3.0](https://github.com/zhouzilu/cTPnet)|Optional local multi-head adapter|
|[Hist2Prot](https://github.com/Jsf826/Hist2Prot)|`local SpotWS`|[CC BY-NC-ND 4.0 (reference)](https://github.com/Jsf826/Hist2Prot)|Independent spot-level proxy, upstream implementation excluded|
|[CTransPath](https://github.com/Xiyue-Wang/TransPath)|`ctranspath.pth`|[GPL-3.0 and use conditions in README](https://github.com/Xiyue-Wang/TransPath)|Local timm interface, separate weights and use terms|
|[H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0)|`pytorch_model.bin`|[Apache-2.0 model card](https://huggingface.co/bioptimus/H-optimus-0)|External checkpoint via timm|

The scLinear algorithm is credited to the [scLinear project](https://github.com/DanHanh/scLinear) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Python implementation adds masked panel handling and fits transformations on training rows. For other external requirements see [installation](docs/installation.md) and the [benchmark guide](docs/benchmarks.md).

## Dataset credits

The checkout includes study-specific indices, split plans and derived summaries. These reflect filtering, assay mapping and aggregation by HiTH. Keep original data citations when reusing results. [Study accessions and assay sources](docs/data_preparation.md) identify the original depositors and linked articles.

- Greenwald, Galili Darnell, Hoefflin and colleagues, [Glioma spatialomics dataset](https://doi.org/10.5281/zenodo.8105466), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The linked GEO record and secondary annotations have separate provenance.
- Felix Marsh-Wakefield, [An open multimodal spatial resource integrating same-tissue transcriptomics, proteomics, and histology](https://doi.org/10.5281/zenodo.21713660), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The four UnumLocalia cores are identified by the study labels.
- [10x Genomics datasets](https://www.10xgenomics.com/datasets), Visium CytAssist gene and protein expression data for breast cancer, glioblastoma and tonsil. Check the specific release and citation guidelines, including the [tonsil add-on data](https://www.10xgenomics.com/datasets/visium-cytassist-gene-and-protein-expression-library-of-human-tonsil-with-add-on-antibodies-h-e-6-5-mm-ffpe-2-standard) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Dataset terms do not license the HiTH software.
