"""
7-mode hallucination suppression framework.
Each mode uses the risk map (pixel-wise std across perturbation consensus)
to suppress hallucinated content in different ways.

Modes:
  0. baseline       - No suppression (original SR)
  1. mean           - Simple averaging (Muller et al. baseline)
  2. hard_mask      - Binary threshold masking
  3. risk_weighted  - Sigmoid soft blending
  4. spatial_blur   - Risk-proportional Gaussian blur
  5. freq_selective - Frequency-domain band-wise suppression
  6. ema_reweighted - Iterative EMA reweighting + freq_selective
"""
import torch
import torch.nn.functional as F
import math

from .perturbation import calibrated_noise_perturbation
from .centering import center_samples
from .sharpening import risk_guided_sharpening


def apply_suppression(mode, sr_original, all_srs, mean_sr, risk_map, config):
    """
    Apply one of the 7 suppression modes.

    Args:
        mode: str, one of the 7 mode names
        sr_original: (B, 1, H, W) original SR (from centered all_srs[0])
        all_srs: (K+1, B, 1, H, W) all SR outputs (possibly centered)
        mean_sr: (B, 1, H, W) mean of all SRs
        risk_map: (B, 1, H, W) std of all SRs
        config: config namespace with consensus parameters

    Returns:
        consensus_sr: (B, 1, H, W) suppressed output
        metadata: dict with additional info
    """
    metadata = {}
    threshold = config.get('threshold', None)
    if threshold is None:
        threshold = risk_map.median()

    if mode == "baseline":
        consensus_sr = sr_original

    elif mode == "mean":
        consensus_sr = mean_sr

    elif mode == "hard_mask":
        mask = (risk_map < threshold).float()
        consensus_sr = sr_original * mask + mean_sr * (1 - mask)
        metadata['mask'] = mask

    elif mode == "risk_weighted":
        temperature = threshold * 0.3 + 1e-8
        weight = torch.sigmoid((risk_map - threshold) / temperature)
        consensus_sr = sr_original * (1 - weight) + mean_sr * weight
        metadata['weight'] = weight

    elif mode == "spatial_blur":
        sigma_max = config.get('sigma_max', 2.0)
        consensus_sr = _spatial_blur_suppression(
            sr_original, risk_map, threshold, sigma_max)

    elif mode == "freq_selective":
        n_bands = config.get('freq_bands', 8)
        consensus_sr, freq_risk = _freq_selective_suppression(
            sr_original, all_srs, mean_sr, threshold, n_bands)
        metadata['freq_risk'] = freq_risk

    elif mode == "ema_reweighted":
        n_iters = config.get('ema_iters', 3)
        ema_decay = config.get('ema_decay', 0.95)
        n_bands = config.get('freq_bands', 8)
        robust_mean = iterative_ema_reweighting(all_srs, n_iters, ema_decay)
        consensus_sr, freq_risk = _freq_selective_suppression(
            sr_original, all_srs, robust_mean, threshold, n_bands)
        metadata['freq_risk'] = freq_risk
        metadata['robust_mean'] = robust_mean

    else:
        raise ValueError(f"Unknown mode: {mode}")

    return consensus_sr, metadata


def _spatial_blur_suppression(sr_original, risk_map, threshold, sigma_max=2.0):
    """Spatially-varying Gaussian blur proportional to risk."""
    B, C, H, W = sr_original.shape
    risk_norm = (risk_map - risk_map.min()) / (risk_map.max() - risk_map.min() + 1e-8)

    blur_levels = 5
    blurred = [sr_original]
    for i in range(1, blur_levels):
        sigma = sigma_max * i / blur_levels
        k_size = int(6 * sigma + 1) | 1
        k_size = max(k_size, 3)
        kernel_1d = torch.exp(
            -torch.arange(k_size, dtype=torch.float32, device=sr_original.device)
            .sub(k_size // 2).pow(2) / (2 * sigma ** 2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_h = kernel_1d.reshape(1, 1, k_size, 1)
        kernel_w = kernel_1d.reshape(1, 1, 1, k_size)
        pad = k_size // 2
        # Separable Gaussian: vertical then horizontal
        current_b = F.conv2d(
            F.pad(sr_original, (0, 0, pad, pad), mode='reflect'),
            kernel_h.expand(C, -1, -1, -1), groups=C)
        current_b = F.conv2d(
            F.pad(current_b, (pad, pad, 0, 0), mode='reflect'),
            kernel_w.expand(C, -1, -1, -1), groups=C)
        blurred.append(current_b)

    level_idx = (risk_norm * (blur_levels - 1)).clamp(0, blur_levels - 1)
    level_low = level_idx.long().clamp(0, blur_levels - 2)
    level_frac = level_idx - level_low.float()

    result = torch.zeros_like(sr_original)
    for b_idx in range(B):
        for lvl in range(blur_levels - 1):
            mask = (level_low[b_idx] == lvl).float()
            frac = level_frac[b_idx] * mask
            result[b_idx] += ((1 - frac) * blurred[lvl][b_idx] * mask +
                              frac * blurred[lvl + 1][b_idx] * mask)
    return result


def _freq_selective_suppression(sr_original, all_srs, mean_sr, threshold, n_bands=8):
    """Frequency-domain band-wise suppression.

    Uses per-band coefficient of variation (CV) as frequency-domain risk.
    Threshold is computed as median of band CVs (not spatial-domain risk),
    ensuring the comparison is in consistent units.
    """
    B, C, H, W = sr_original.shape
    sr_fft = torch.fft.fft2(sr_original)
    mean_fft = torch.fft.fft2(mean_sr)

    all_fft = torch.fft.fft2(all_srs)
    all_fft_mag = torch.abs(all_fft)
    band_risk = torch.zeros(n_bands, device=sr_original.device)

    fy = torch.fft.fftfreq(H, device=sr_original.device)
    fx = torch.fft.fftfreq(W, device=sr_original.device)
    FY, FX = torch.meshgrid(fy, fx, indexing='ij')
    freq_r = torch.sqrt(FX ** 2 + FY ** 2)
    max_freq = freq_r.max()
    band_edges = torch.linspace(0, max_freq, n_bands + 1, device=sr_original.device)

    # First pass: compute per-band CV risk
    for i in range(n_bands):
        band_mask = (freq_r >= band_edges[i]) & (freq_r < band_edges[i + 1])
        if not band_mask.any():
            continue
        band_mag = all_fft_mag[:, :, :, band_mask]
        band_std = band_mag.std(dim=0)
        band_mean_mag = band_mag.mean(dim=0)
        cv = band_std / (band_mean_mag + 1e-8)
        band_risk[i] = cv.mean()

    # Frequency-domain threshold: median of band CVs (consistent units)
    nonzero_risk = band_risk[band_risk > 0]
    freq_threshold = nonzero_risk.median() if len(nonzero_risk) > 0 else band_risk.mean()

    # Second pass: suppress bands above threshold
    result_fft = sr_fft.clone()
    for i in range(n_bands):
        if band_risk[i] <= freq_threshold:
            continue
        band_mask = (freq_r >= band_edges[i]) & (freq_r < band_edges[i + 1])
        if not band_mask.any():
            continue
        suppression_weight = torch.clamp(
            (band_risk[i] - freq_threshold) / (freq_threshold + 1e-8), 0, 1)
        result_fft[:, :, band_mask] = (
            (1 - suppression_weight) * sr_fft[:, :, band_mask] +
            suppression_weight * mean_fft[:, :, band_mask])

    consensus_sr = torch.fft.ifft2(result_fft).real
    return consensus_sr, band_risk


def iterative_ema_reweighting(all_srs, n_iters=3, ema_decay=0.95):
    """Outlier sample downweighting via iterative robust averaging."""
    consensus = all_srs.mean(dim=0)
    for i in range(n_iters):
        distances = ((all_srs - consensus.unsqueeze(0)) ** 2).mean(
            dim=(-2, -1), keepdim=True)
        weights = torch.exp(-distances / (2 * distances.median() + 1e-8))
        weights = weights / weights.sum(dim=0, keepdim=True)
        new_consensus = (weights * all_srs).sum(dim=0)
        consensus = ema_decay * consensus + (1 - ema_decay) * new_consensus
    return consensus


def full_pipeline(model, x_lr, K=5, strength=0.5, mode="freq_selective",
                  use_centering=True, use_sharpening=True, config=None):
    """
    Full Perturbation Consensus pipeline.
    x_lr in [0, 1] -> consensus_sr in [0, 1].
    """
    if config is None:
        config = {
            'threshold': None, 'sigma_max': 2.0, 'freq_bands': 8,
            'ema_iters': 3, 'ema_decay': 0.95, 'sharpening_alpha_max': 0.5,
            'noise_type': 'poisson_gaussian', 'poisson_alpha': 1.0,
            'read_noise_sigma': 0.02,
        }

    noise_type = config.get('noise_type', 'poisson_gaussian')
    poisson_alpha = config.get('poisson_alpha', 1.0)
    read_noise_sigma = config.get('read_noise_sigma', 0.02)

    # x_lr is [0,1]; model.inference expects [-1,1]
    lr_norm = x_lr * 2 - 1

    # Original + K perturbed inferences, output in [0,1]
    sr_outputs = [((model.inference(lr_norm) + 1) / 2).clamp(0, 1)]
    for k in range(K):
        x_pert = calibrated_noise_perturbation(
            x_lr, strength, noise_type, poisson_alpha, read_noise_sigma)
        sr = model.inference(x_pert * 2 - 1)
        sr_outputs.append(((sr + 1) / 2).clamp(0, 1))

    all_srs = torch.stack(sr_outputs, dim=0)  # (K+1, B, 1, H, W)

    # Keep uncentered original for baseline mode
    sr_original_raw = all_srs[0].clone()

    if use_centering:
        all_srs = center_samples(all_srs)

    sr_original = all_srs[0]
    mean_sr = all_srs.mean(dim=0)
    risk_map = all_srs.std(dim=0)

    # Baseline returns the unmodified original (not affected by centering)
    if mode == "baseline":
        return sr_original_raw, risk_map, sr_original_raw, {}

    consensus_sr, metadata = apply_suppression(
        mode, sr_original, all_srs, mean_sr, risk_map, config)

    if use_sharpening:
        alpha_max = config.get('sharpening_alpha_max', 0.5)
        consensus_sr = risk_guided_sharpening(consensus_sr, risk_map, alpha_max)

    consensus_sr = consensus_sr.clamp(0, 1)

    return consensus_sr, risk_map, sr_original_raw, metadata
