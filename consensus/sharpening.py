"""
Risk-guided adaptive sharpening.
Low risk regions: sharpen aggressively (safe, no hallucination).
High risk regions: no sharpening (avoid amplifying hallucination).
"""
import torch
import torch.nn.functional as F


def risk_guided_sharpening(consensus_sr, risk_map, alpha_max=0.5, threshold=None):
    """
    Apply unsharp masking with risk-adaptive strength.

    Args:
        consensus_sr: (B, 1, H, W) consensus output
        risk_map: (B, 1, H, W) per-pixel risk (std of perturbation outputs)
        alpha_max: maximum sharpening strength
        threshold: risk threshold for sigmoid transition (None = median)

    Returns:
        sharpened: (B, 1, H, W) sharpened output
    """
    if threshold is None:
        threshold = risk_map.median()

    temperature = threshold * 0.3 + 1e-8
    # Low risk -> high alpha (sharpen), High risk -> low alpha (no sharpen)
    alpha = alpha_max * (1 - torch.sigmoid((risk_map - threshold) / temperature))

    # Unsharp mask: Gaussian blur kernel
    blur_kernel = torch.tensor(
        [[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32
    ).reshape(1, 1, 3, 3).to(consensus_sr.device) / 16.0

    blurred = F.conv2d(consensus_sr, blur_kernel, padding=1)
    high_freq = consensus_sr - blurred

    sharpened = consensus_sr + alpha * high_freq
    return sharpened
