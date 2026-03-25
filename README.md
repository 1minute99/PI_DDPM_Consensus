# PI-DDPM with Perturbation Consensus

Physics-Informed Denoising Diffusion Probabilistic Model (PI-DDPM) with a perturbation consensus framework for hallucination-suppressed super-resolution of fluorescence microscopy images.

## Overview

This project combines:
- **PI-DDPM**: A diffusion model that incorporates a physical forward model (PSF convolution) to guide super-resolution via residual learning.
- **Perturbation Consensus**: Runs multiple perturbed inferences and combines them to suppress hallucinated details, producing pixel-wise uncertainty (risk) maps.

Targets the **BioSR dataset** (Microtubules) — widefield fluorescence microscopy inputs, super-resolved outputs.

## Project Structure

```
configs/          # YAML configuration
consensus/        # Perturbation consensus framework (7 suppression modes)
pi_ddpm/          # Diffusion model core (UNet, DDPM/DDIM sampling, forward model, EMA)
data/             # BioSR dataset loader
evaluation/       # Metrics (PSNR, SSIM, FRC, SQUIRREL RSE, frequency analysis)
scripts/          # Training, inference, evaluation, ablation, figure generation
```

## Usage

### Training

```bash
python scripts/train.py --config configs/config.yaml --output_dir outputs/
```

### Inference

```bash
python scripts/inference.py \
  --input image.tif \
  --checkpoint outputs/checkpoints/best.pt \
  --config configs/config.yaml \
  --output_dir outputs/inference/ \
  --mode freq_selective \
  --K 5 \
  --strength 0.5
```

### Evaluation & Ablation

```bash
python scripts/run_evaluation.py
python scripts/run_ablation.py
python scripts/compare_ddpm_ddim.py
python scripts/generate_paper_figures.py
```

## Dependencies

- Python 3.8+
- PyTorch (CUDA recommended)
- NumPy, SciPy, scikit-image, tifffile, PyYAML, TensorBoard

