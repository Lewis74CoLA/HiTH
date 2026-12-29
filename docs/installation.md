# Installation

Use Python 3.11 on Linux. Follow the root quick start for the CPU model. Install `python -m pip install '.[images,analysis]'` for the full data and plotting path. Alternatively run `conda env create -f environment.yml` from the checkout. The latter installs the project in editable mode. Keep the checkout for manifests, scripts and examples. Run commands from its root.

`requirements/tested.txt` lists selected direct versions used for numerical checks. It is a constraints file, not a cross-platform solver lock. Install matching PyTorch and torchvision builds for your hardware. Whole-slide inputs may also require the OpenSlide native library. Numcodecs supports compressed image chunks. Check project-specific extras and import paths in the benchmark guide.

For controlled comparisons set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1` in the environment before starting Python. Use CPU for reference fitting. Encoder extraction and supported comparators accept `--device cuda` with a compatible runtime. Batch size, device and BLAS implementation can change floating-point results.

```bash
python -m pip check
python tests/contracts.py
python tests/images.py
python tests/arms.py demo
```

The last command uses the quick-start data. Images require the images extra. One clean installation was assembled offline from cached conda packages and wheels. The optional MIPHEI-ViT path uses a separate environment.
