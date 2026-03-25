"""
Intensity centering for Perturbation Consensus.
Removes global intensity offset so that risk maps capture structural differences only.

Addresses the issue observed by Müller et al. 2024:
"high uncertainty regions correspond to brighter areas"
→ This is Poisson noise characteristic, not hallucination.
"""
import torch


def center_samples(all_srs):
    """
    Remove per-sample global intensity offset.
    After centering, variance captures only structural differences.

    Args:
        all_srs: (K+1, B, 1, H, W) stacked SR outputs
                 [0] = original SR, [1:] = perturbed SRs

    Returns:
        centered: (K+1, B, 1, H, W) centered SR outputs
    """
    # Per-sample mean intensity
    mean_intensities = all_srs.mean(dim=(-2, -1), keepdim=True)  # (K+1, B, 1, 1, 1)
    # Offset relative to original (index 0)
    offsets = mean_intensities - mean_intensities[0:1]
    centered = all_srs - offsets
    return centered
