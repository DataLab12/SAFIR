# SAFIR

**Spatially-aware Activation Function for Implicit Neural Representations**  
Ehsan Zeraatkar and Jelena Tešić · Computer Vision and Image Understanding

SAFIR fits an image as a coordinate-based function. A small CNN predicts a spatial frequency map from the coordinate grid. The adaptive SIREN uses that map in its sinusoidal layers and learns the image and frequency map jointly through reconstruction loss.

## Setup and quick start

Use Python 3.10 or later and install a matching PyTorch and torchvision pair for your CPU or CUDA environment.

```sh
python -m pip install -r requirements.txt
python experiments/DIV2K.py --synthetic --size 16 --steps 2 --device cpu --seed 11 --output runs/smoke
python experiments/Cameraman.py --output runs/cameraman
python experiments/DIV2K.py --image data/0328.png --output runs/div2k
```

Each script runs its original comparison methods and writes plots and summaries to the output directory. Choose a separate output directory per run. Use `--help` for options. The smoke-test seed is an example. The original scripts did not encode a common seed.

## Reconstruction experiments

| Dataset | Script in `experiments/` | Original input | Default size | Default optimizer steps |
|---|---|---|---:|---:|
| Cameraman | `Cameraman.py` | Built-in scikit-image camera image | 256 | 500 |
| Urban100 | `urban.py` | `img_068_SRF_2_HR.png` | 512 | 5,000 |
| DIV2K | `DIV2K.py` | `0328.png` | 512 | 50,000 |
| Set5 | `set5.py` | `img_001_SRF_2_HR.png` | 512 | 50,000 |
| Set14 | `set14.py` | `monarch.png` | 512 | 50,000 |
| CelebA-HQ | `celebA.py` | `4020.jpg` | 512 | 50,000 |

These are per-image fits. The original scripts use Adam with learning rate 0.0001. Supply benchmark images separately via `--image`. Use `--steps 50000` to try the separate 50,000-step Urban100 configuration and consult its archived script before using it for a comparison.

## Predictor ablations and baselines

- `omega_strategies/` contains the original CNN, MLP, and KAN frequency predictor notebooks with stored execution outputs cleared. Review each notebook's input paths and settings before running it.
- `reference/sota/` preserves the supplied comparison scripts, notebooks and selected result summaries with their archive-relative paths. This includes the separate STAF and SASNet runs under `Run Results on leap2/<dataset>/recentalgorithms/`. The archived scripts can require original image filenames, additional dependencies, and CUDA. See [the experiment notes](REPRODUCIBILITY.md) for the relationship between these files and the manuscript.
- The supplied SAFIR archive includes the Apache 2.0 license. Confirm redistribution terms for the separately archived baseline implementations before publishing those files. Dataset images are obtained separately from their respective sources.

## Citation

Zeraatkar, E., & Tešić, J. (2026). SAFIR: Spatially-aware Activation Function for Implicit Neural Representations. *Computer Vision and Image Understanding*, 268, Article 104754. [https://doi.org/10.1016/j.cviu.2026.104754](https://doi.org/10.1016/j.cviu.2026.104754)

```bibtex
@article{zeraatkar2026safir,
  author  = {Zeraatkar, Ehsan and Te{\v{s}}i{\'c}, Jelena},
  title   = {{SAFIR}: Spatially-aware Activation Function for Implicit Neural Representations},
  journal = {Computer Vision and Image Understanding},
  year    = {2026},
  volume  = {268},
  pages   = {104754},
  doi     = {10.1016/j.cviu.2026.104754}
}
```
