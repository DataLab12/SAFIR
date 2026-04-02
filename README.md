# SAFIR: Spatially-aware Activation Function for Implicit Neural Representations

<p align="center">
  <img src="assets/safir_arch.png" alt="SAFIR Architecture" width="720"/>
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.cviu.2026.XXXXXX">
    <img src="https://img.shields.io/badge/Paper-CVIU%202026-blue" alt="Paper"/>
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green" alt="License"/>
  </a>
  <img src="https://img.shields.io/badge/Python-3.8%2B-yellow" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-orange" alt="PyTorch"/>
</p>

---

## Abstract

Neural Implicit Representations (INRs) have reshaped a range of vision tasks by modeling signals as continuous functions, yet existing architectures, such as SIREN, suffer from **spectral bias** due to their reliance on spatially uniform frequency parameters. This work introduces **SAFIR**, a novel spatially-aware adaptive frequency modulation framework that learns **coordinate-dependent frequency parameters** via a convolutional omega-prediction network.

SAFIR enables adaptive allocation of high- and low-frequency components across spatial regions, addressing the persistent problem of over-smoothing or overfitting in conventional INRs. Extensive evaluations on five benchmark datasets demonstrate that SAFIR offers substantial improvements in PSNR and SSIM for 2D image reconstruction, super-resolution, and generative vision tasks, while also achieving superior parameter efficiency and faster convergence than state-of-the-art alternatives.

---

## Key Idea

Standard SIREN applies a **fixed global ω₀** to all spatial locations:

```
hₗ = sin(ω₀ · (Wₗ hₗ₋₁ + bₗ))
```

SAFIR replaces this with a **learned, spatially varying** frequency map:

```
ω₀(x, y) = f_ω(x, y; θ_ω)          ← predicted by a small CNN
hₗ = sin(ω₀(x,y) ⊙ (Wₗ hₗ₋₁ + bₗ))  ← element-wise modulation
```

This allows the network to automatically assign high frequencies to fine-detail regions and low frequencies to smooth areas, without manual tuning.

---

## Results

### Comparison with State-of-the-Art (Cameraman dataset, 500 epochs)

| Method | PSNR ↑ | SSIM ↑ | Params | FLOPs (G) | Train Time (s) |
|---|---|---|---|---|---|
| CNN | 19.30 | 0.3737 | 3.5M | 0.98 | 3828 |
| MLP | 17.57 | 0.2201 | 0.18M | 30.24 | 597 |
| NeRF | 24.33 | 0.5634 | 0.2M | 27.22 | 407 |
| WIRE | 17.17 | 0.3183 | 0.2M | 31.24 | 1679 |
| INCODE | 17.25 | 0.2202 | 0.17M | 30.24 | 597 |
| STAF | 48.30 | 0.9889 | 0.2M | 0.19 | 25234 |
| **SAFIR (ours)** | **106.2** | **1.00** | **0.22M** | **27.89** | **483** |

### Multi-Dataset Evaluation (PSNR in dB)

| Method | Urban100 | DIV2K | Set5 | Set14 | CelebA-HQ | Average |
|---|---|---|---|---|---|---|
| NeRF | 32.10 | 32.67 | 39.63 | 38.37 | 40.55 | 36.66 |
| SIREN | 36.12 | 34.23 | 34.13 | 39.43 | 39.76 | 36.73 |
| STAF | 39.81 | **39.12** | 44.94 | 41.99 | 39.57 | 41.08 |
| **SAFIR (ours)** | **42.64** | 38.60 | **46.02** | **46.54** | **48.31** | **44.42** |

---

## Repository Structure

```
SAFIR/
├── omega_strategies/           ← Jupyter notebooks for all ω₀ predictor variants
│   ├── README.md               ← Detailed guide to the notebooks
│   ├── Adaptive_Omega0_SIREN_V01.ipynb
│   ├── Adaptive_NNbasedOmega0_SIREN_V03.ipynb
│   ├── Adaptive_NNbasedfixedinitialOmega0_SIREN30_V03.ipynb
│   ├── Adaptive_NNbasedfixedinitialOmega0_SIREN100_V03.ipynb
│   ├── NNbased_SAFIR_initialomega30.ipynb
│   ├── Adaptive_modifiedCNNbasedOmega0_SIREN_V03-1.ipynb  ← SAFIR (best)
│   └── Adaptive_KANbasedOmega0_SIREN_V03.ipynb
├── assets/                     ← Figures for this README
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

---

## Installation

```bash
git clone https://github.com/ehsanzeraatkar/SAFIR.git
cd SAFIR
pip install -r requirements.txt
```

**Requirements:** Python 3.8+, PyTorch 2.0+, CUDA (optional but recommended).

---

## Quick Start

All notebooks in `omega_strategies/` are self-contained and use the built-in Cameraman image — no external dataset download needed.

```bash
cd omega_strategies
jupyter notebook Adaptive_modifiedCNNbasedOmega0_SIREN_V03-1.ipynb
```

To run the KAN-based variant (note: significantly longer training time):

```bash
jupyter notebook Adaptive_KANbasedOmega0_SIREN_V03.ipynb
```

See [`omega_strategies/README.md`](omega_strategies/README.md) for a full description of every notebook and the recommended reading order.

---

## Method

### Architecture

The SAFIR framework uses a **dual-pathway design**:

1. **ω Prediction Network** — a 3-layer CNN that takes the full 2D coordinate grid `(x, y)` as input and outputs a spatially varying frequency map `ω₀(x, y)` in the range `[1, 200]`.
2. **Adaptive SIREN** — a standard SIREN where each layer's activations are modulated by the predicted per-coordinate ω₀ via element-wise multiplication.

Both networks are trained jointly end-to-end using MSE loss.

### Omega Predictor Variants Compared

| Predictor | Inductive Bias | Outcome |
|---|---|---|
| Fixed scalar (vanilla SIREN) | None | Global frequency trade-off; spectral bias |
| MLP | None | Per-coordinate prediction, no spatial context |
| CNN | Local spatial correlations | **Best reconstruction quality** |
| KAN | Learnable splines | High expressivity; training instability |

The CNN predictor succeeds because the frequency field ω(x, y) exhibits **strong local spatial correlations** — exactly the structure that convolutional weight sharing is designed to exploit.

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{zeraatkar2026safir,
  title     = {{SAFIR}: Spatially-aware Activation Function for Implicit Neural Representations},
  author    = {Zeraatkar, Ehsan and Te{\v{s}}i{\'c}, Jelena},
  journal   = {Computer Vision and Image Understanding},
  year      = {2026},
  publisher = {Elsevier}
}
```

---

## Acknowledgements

This work was conducted at the **Department of Computer Science, Texas State University**. We thank the authors of [SIREN](https://github.com/vsitzmann/siren), [WIRE](https://github.com/vishwa91/wire), [INCODE](https://github.com/xmindflow/INCODE), and [STAF](https://arxiv.org/abs/2502.00869) for releasing their code, which facilitated fair comparison.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
