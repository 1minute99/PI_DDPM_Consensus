"""
Calibrated noise perturbation for Perturbation Consensus framework.
Implements microscopy-physics-calibrated Poisson-Gaussian noise model.
"""
import torch


def calibrated_noise_perturbation(x_lr, strength, noise_type="poisson_gaussian",
                                   poisson_alpha=1.0, read_noise_sigma=0.02):
    """
    현미경 물리에 calibrated된 noise perturbation.

    Poisson-Gaussian noise model:
    x_noisy = Poisson(x * alpha) / alpha + N(0, sigma^2)

    Args:
        x_lr: (B, 1, H, W) input LR image, values in [0, 1]
        strength: float, noise strength (0=no noise, 1=full noise)
        noise_type: "poisson_gaussian" or "gaussian"
        poisson_alpha: Poisson scaling factor
        read_noise_sigma: Gaussian read noise std

    Returns:
        x_noisy: (B, 1, H, W) perturbed image
    """
    if noise_type == "poisson_gaussian":
        # Poisson component (signal-dependent)
        alpha = poisson_alpha / (strength + 1e-8)
        x_scaled = (x_lr * alpha).clamp(min=0)
        x_poisson = torch.poisson(x_scaled) / alpha

        # Gaussian component (read noise)
        x_gaussian = torch.randn_like(x_lr) * read_noise_sigma * strength

        x_noisy = x_poisson + x_gaussian
    else:
        # Simple Gaussian fallback
        x_noisy = x_lr + torch.randn_like(x_lr) * strength * 0.1

    return x_noisy.clamp(0, 1)
