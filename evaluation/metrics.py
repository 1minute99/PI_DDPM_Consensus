"""
Evaluation metrics for PI-DDPM + Consensus framework.

Includes:
- Standard: PSNR, SSIM, MS-SSIM
- Hallucination: SQUIRREL RSE
- Sharpness: Laplacian variance
- Frequency: band preservation ratio, FRC
- Validation: risk-RSE correlation
"""
import torch
import torch.nn.functional as F
import numpy as np
from scipy.stats import pearsonr
from skimage.metrics import structural_similarity as ssim_fn


def compute_psnr(pred, gt, data_range=1.0):
    """
    Peak Signal-to-Noise Ratio.
    Args:
        pred, gt: (B, 1, H, W) or (1, H, W) tensors
    Returns:
        float PSNR value
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().float()
        gt = gt.detach().cpu().float()
    mse = ((pred - gt) ** 2).mean()
    if mse == 0:
        return float('inf')
    return (10 * torch.log10(data_range ** 2 / mse)).item()


def compute_ssim(pred, gt):
    """
    Structural Similarity Index.
    Args:
        pred, gt: (B, 1, H, W) tensors
    Returns:
        float SSIM value
    """
    pred_np = pred.detach().cpu().squeeze().numpy()
    gt_np = gt.detach().cpu().squeeze().numpy()
    if pred_np.ndim == 2:
        return ssim_fn(pred_np, gt_np, data_range=1.0)
    # Batch: average over batch
    vals = []
    for i in range(pred_np.shape[0]):
        p = pred_np[i] if pred_np.ndim == 3 else pred_np[i, 0]
        g = gt_np[i] if gt_np.ndim == 3 else gt_np[i, 0]
        vals.append(ssim_fn(p, g, data_range=1.0))
    return np.mean(vals)


def compute_ms_ssim(pred, gt, weights=None):
    """
    Multi-Scale SSIM (simplified implementation).
    """
    if weights is None:
        weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]

    levels = len(weights)
    ssim_vals = []
    cs_vals = []

    pred_f = pred.detach().cpu().float()
    gt_f = gt.detach().cpu().float()

    for i in range(levels):
        s = compute_ssim(pred_f, gt_f)
        ssim_vals.append(s)
        cs_vals.append(s)  # Simplified: use ssim as cs approximation

        if i < levels - 1:
            pred_f = F.avg_pool2d(pred_f, 2)
            gt_f = F.avg_pool2d(gt_f, 2)

    ms_ssim = 1.0
    for i in range(levels - 1):
        ms_ssim *= cs_vals[i] ** weights[i]
    ms_ssim *= ssim_vals[-1] ** weights[-1]

    return ms_ssim


def compute_squirrel_rse(sr, lr, psf_fft=None, forward_model=None):
    """
    SQUIRREL Resolution-Scaled Error.
    RSE(i,j) = |lr(i,j) - (sr * psf)(i,j)|

    Measures hallucination by checking physical consistency:
    if we degrade SR back to LR resolution, it should match the input.

    Args:
        sr: (B, 1, H, W) super-resolved image
        lr: (B, 1, H, W) low-resolution input
        psf_fft: precomputed PSF FFT (optional)
        forward_model: ForwardModel instance (optional)

    Returns:
        rse: (B, 1, H, W) per-pixel RSE map
        rse_mean: float, mean RSE
    """
    if forward_model is not None:
        sr_degraded = forward_model.degrade(sr)
    elif psf_fft is not None:
        sr_fft = torch.fft.fft2(sr)
        sr_degraded = torch.fft.ifft2(sr_fft * psf_fft).real
    else:
        # Fallback: simple downscale + upscale as degradation proxy
        H, W = lr.shape[-2:]
        sr_degraded = F.interpolate(
            F.interpolate(sr, size=(H // 2, W // 2), mode='bilinear', align_corners=False),
            size=(H, W), mode='bilinear', align_corners=False
        )

    # Ensure same size
    if sr_degraded.shape[-2:] != lr.shape[-2:]:
        sr_degraded = F.interpolate(sr_degraded, size=lr.shape[-2:],
                                     mode='bilinear', align_corners=False)

    # Least-squares intensity normalization (Culley et al. 2018):
    # Fit a*sr_degraded + b ≈ lr to remove global intensity mismatch
    sd_flat = sr_degraded.detach().reshape(-1)
    lr_flat = lr.detach().reshape(-1)
    a = ((sd_flat * lr_flat).mean() - sd_flat.mean() * lr_flat.mean()) / \
        (sd_flat.var() + 1e-8)
    b = lr_flat.mean() - a * sd_flat.mean()
    sr_degraded_norm = a * sr_degraded + b

    rse = (lr - sr_degraded_norm).abs()
    return rse, rse.mean().item()


def compute_sharpness(image):
    """
    Sharpness measured by Laplacian variance.
    Higher = sharper image.

    Args:
        image: (B, 1, H, W) tensor

    Returns:
        float sharpness value
    """
    laplacian = torch.tensor(
        [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
        dtype=torch.float32
    ).reshape(1, 1, 3, 3).to(image.device)

    edges = F.conv2d(image.detach().float(), laplacian, padding=1)
    return edges.var().item()


def compute_freq_preservation_ratio(original, consensus, n_bands=8):
    """
    Per-frequency-band preservation ratio.
    Ratio of consensus energy to original energy in each band.

    Args:
        original: (B, 1, H, W) original SR
        consensus: (B, 1, H, W) consensus SR

    Returns:
        ratios: list of n_bands floats
    """
    H, W = original.shape[-2:]

    orig_fft = torch.fft.fft2(original.detach().float())
    cons_fft = torch.fft.fft2(consensus.detach().float())

    orig_mag = torch.abs(orig_fft)
    cons_mag = torch.abs(cons_fft)

    # Frequency radius map
    fy = torch.fft.fftfreq(H, device=original.device)
    fx = torch.fft.fftfreq(W, device=original.device)
    FY, FX = torch.meshgrid(fy, fx, indexing='ij')
    freq_r = torch.sqrt(FX ** 2 + FY ** 2)
    max_freq = freq_r.max()

    band_edges = torch.linspace(0, max_freq, n_bands + 1, device=original.device)
    ratios = []

    for i in range(n_bands):
        mask = (freq_r >= band_edges[i]) & (freq_r < band_edges[i + 1])
        if not mask.any():
            ratios.append(1.0)
            continue

        orig_energy = orig_mag[:, :, mask].pow(2).sum()
        cons_energy = cons_mag[:, :, mask].pow(2).sum()
        ratio = (cons_energy / (orig_energy + 1e-8)).item()
        ratios.append(min(ratio, 2.0))  # cap at 2.0

    return ratios


def compute_frc(image1, image2, n_rings=None):
    """
    Fourier Ring Correlation.
    Measures resolution by correlating two images in Fourier space
    ring by ring.

    Args:
        image1, image2: (B, 1, H, W) or (1, H, W) tensors

    Returns:
        frc_curve: list of (spatial_freq, correlation) tuples
    """
    if image1.dim() == 4:
        image1 = image1[0, 0]
    if image2.dim() == 4:
        image2 = image2[0, 0]

    image1 = image1.detach().cpu().float()
    image2 = image2.detach().cpu().float()

    H, W = image1.shape
    if n_rings is None:
        n_rings = min(H, W) // 2

    fft1 = torch.fft.fftshift(torch.fft.fft2(image1))
    fft2 = torch.fft.fftshift(torch.fft.fft2(image2))

    cy, cx = H // 2, W // 2
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    r = torch.sqrt((x - cx).float() ** 2 + (y - cy).float() ** 2)

    frc_curve = []
    for ring in range(1, n_rings + 1):
        mask = (r >= ring - 0.5) & (r < ring + 0.5)
        if mask.sum() == 0:
            continue

        numerator = (fft1[mask] * fft2[mask].conj()).real.sum()
        denom1 = (fft1[mask].abs() ** 2).sum()
        denom2 = (fft2[mask].abs() ** 2).sum()
        denom = torch.sqrt(denom1 * denom2) + 1e-8

        frc = (numerator / denom).item()
        spatial_freq = ring / min(H, W)
        frc_curve.append((spatial_freq, frc))

    return frc_curve


def compute_risk_rse_correlation(risk_map, rse_map):
    """
    Pearson correlation between risk map and RSE map.
    High correlation = risk map reliably predicts hallucination.

    Args:
        risk_map: (B, 1, H, W) pixel-wise risk
        rse_map: (B, 1, H, W) pixel-wise RSE

    Returns:
        correlation: float
        p_value: float
    """
    risk_flat = risk_map.detach().cpu().numpy().flatten()
    rse_flat = rse_map.detach().cpu().numpy().flatten()

    # Remove zero/nan
    valid = np.isfinite(risk_flat) & np.isfinite(rse_flat)
    if valid.sum() < 10:
        return 0.0, 1.0

    corr, p_val = pearsonr(risk_flat[valid], rse_flat[valid])
    return corr, p_val


def compute_all_metrics(sr, gt, lr, risk_map=None, forward_model=None,
                        sr_original=None):
    """
    Compute all metrics for a single image pair.

    Args:
        sr: consensus SR output
        gt: ground truth
        lr: low-resolution input
        risk_map: per-pixel risk (std of perturbation outputs)
        forward_model: ForwardModel for SQUIRREL RSE
        sr_original: original SR (before consensus) for freq preservation

    Returns:
        dict with all metric values
    """
    results = {}

    # Standard metrics
    results['psnr'] = compute_psnr(sr, gt)
    results['ssim'] = compute_ssim(sr, gt)
    results['sharpness'] = compute_sharpness(sr)
    results['sharpness_gt'] = compute_sharpness(gt)

    # Hallucination metric
    rse_map, rse_mean = compute_squirrel_rse(sr, lr, forward_model=forward_model)
    results['rse_mean'] = rse_mean
    results['rse_map'] = rse_map

    # Risk-RSE correlation (if risk map available)
    if risk_map is not None:
        corr, p_val = compute_risk_rse_correlation(risk_map, rse_map)
        results['risk_rse_corr'] = corr
        results['risk_rse_pval'] = p_val

    # Frequency preservation ratio (if original SR available)
    if sr_original is not None:
        results['freq_preservation'] = compute_freq_preservation_ratio(
            sr_original, sr)

    return results
