"""Command-line options shared by the six reconstruction experiments."""

import argparse
import json
import math
import os
from pathlib import Path


def parse_options(*, default_size, default_steps, default_image):
    parser = argparse.ArgumentParser(description="Run a SAFIR image reconstruction comparison.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=default_steps)
    parser.add_argument("--size", type=int, default=default_size, help="Square image side length")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, help="PyTorch seed")
    parser.add_argument("--output", type=Path, default=Path.cwd(), help="Directory for plots and results")
    if default_image is not None:
        source = parser.add_mutually_exclusive_group()
        source.add_argument("--image", type=Path, default=Path(default_image))
        source.add_argument("--synthetic", action="store_true", help="Use a generated image for a smoke test")

    options = parser.parse_args()
    if options.steps < 1 or options.size < 7 or not math.isfinite(options.lr) or options.lr <= 0:
        parser.error("Expected at least one step, image size of at least 7 (for SSIM), and a finite positive learning rate.")
    if default_image is not None:
        if options.synthetic:
            options.image = None
        else:
            options.image = options.image.resolve()
            if not options.image.is_file():
                parser.error(f"Input image does not exist: {options.image}. Use --image or --synthetic.")
    options.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLBACKEND", "Agg")
    return options


def write_run_config(options):
    """Record the inputs and settings alongside the legacy reports."""
    config = dict(vars(options))
    config["output"] = str(options.output.resolve())
    if config.get("image") is not None:
        config["image"] = str(config["image"])
    (options.output / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
