# Experiment notes

The six scripts in `experiments/` come from the original SAFIR archive. They retain the supplied model definitions, optimizer loops and metric functions. This release adds CLI settings for image path, size, device, optimizer steps, learning rate, seed and output directory. Benchmark image failures stop the run. Synthetic input is available explicitly for quick checks.

The SOTA archive contains multiple versions of comparison scripts, including resolution sweeps and separate 5,000- and 50,000-step runs. The original directory structure under `reference/sota/` associates recovered scripts with their available summaries. Raw dataset files, checkpoints, caches, scheduler logs and rendered outputs are excluded. Baseline copies are retained for provenance and use their original interfaces.

| Manuscript item | Recovered material | Reproduction status |
|---|---|---|
| Cameraman comparison and predictor ablation | `experiments/Cameraman.py`, `reference/sota/cameraman/`, `omega_strategies/` | Script and notebooks recovered. The Cameraman main script runs six methods. Check separate baseline sources for additional rows. |
| Multi-dataset reconstruction comparison | Five RGB drivers and archive folders for each dataset | Each driver fits one image. The supplied versions have different step counts. A verified one-command recreation of the entire table is pending. |
| STAF and SASNet comparison | Dataset-specific sources and available summaries under `recentalgorithms/` | Run separately using the original input names and settings. The main SAFIR drivers do not invoke them. |
| Super-resolution and image generation | Manuscript discussion and reconstruction inputs | The packaged comparison drivers implement per-image reconstruction. Independent task-specific evaluation for super-resolution and generation has not been verified. |

The manuscript's general setup states 500 epochs. The recovered Cameraman driver uses 500 optimizer steps, while the RGB drivers use 5,000 or 50,000. The manuscript also lists Urban100 among the comparison columns but omits it from the dataset list in the experimental setup. Resolve the run-to-table mapping before using the archived results as reproduction targets.

To run the archived Urban100 STAF entry point from its folder, supply an absolute input path using `python train_image.py --input /path/to/img_068_SRF_2_HR.png --inr_model staf`. Review the `--help` options and archived settings for a specific run. The archived SASNet script expects the image filename declared inside its source in the working directory. Some STAF variants include a local requirements file. Optional baseline imports in the recovered sources include OpenCV, SciPy, tqdm, einops, kornia, PyMCubes and torchaudio.

## Verification

All six primary scripts completed two optimizer steps per method at 16×16 on CPU using PyTorch 2.5.1 and torchvision 0.20.1. Cameraman used the built-in image. The RGB drivers were checked with synthetic input and with an explicit PNG path. The CLI also rejected a missing image. Each driver writes a `run_config.json` with the arguments and resolved device. No full-length benchmark or standalone SOTA training run was used to validate manuscript numbers.
