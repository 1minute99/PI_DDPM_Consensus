"""
Frequency-band analysis for hallucination characterization.
Analyzes per-band coefficient of variation to test the hypothesis:
"Hallucination is primarily a high-frequency inconsistency phenomenon."
"""
import torch
import numpy as np


def compute_band_cv(all_srs, n_bands=8):
    """
    Compute per-frequency-band coefficient of variation across perturbation samples.

    Args:
        all_srs: (K+1, B, 1, H, W) stacked SR outputs
        n_bands: number of frequency bands

    Returns:
        band_cvs: (n_bands,) mean CV per band
        band_edges: (n_bands+1,) frequency band edges
    """
    K_plus_1, B, C, H, W = all_srs.shape

    # FFT of all samples
    all_fft = torch.fft.fft2(all_srs.float())
    all_mag = torch.abs(all_fft)

    # Frequency radius map
    fy = torch.fft.fftfreq(H, device=all_srs.device)
    fx = torch.fft.fftfreq(W, device=all_srs.device)
    FY, FX = torch.meshgrid(fy, fx, indexing='ij')
    freq_r = torch.sqrt(FX ** 2 + FY ** 2)
    max_freq = freq_r.max()

    band_edges = torch.linspace(0, max_freq, n_bands + 1, device=all_srs.device)
    band_cvs = torch.zeros(n_bands)

    for i in range(n_bands):
        mask = (freq_r >= band_edges[i]) & (freq_r < band_edges[i + 1])
        if not mask.any():
            continue

        band_mag = all_mag[:, :, :, mask]  # (K+1, B, C, N)
        band_std = band_mag.std(dim=0)     # (B, C, N)
        band_mean = band_mag.mean(dim=0)   # (B, C, N)
        cv = band_std / (band_mean + 1e-8)
        band_cvs[i] = cv.mean().item()

    return band_cvs.numpy(), band_edges.cpu().numpy()


def compute_band_energy(image, n_bands=8):
    """
    Compute per-frequency-band energy of an image.

    Args:
        image: (B, 1, H, W) tensor

    Returns:
        band_energies: (n_bands,) energy per band
    """
    H, W = image.shape[-2:]
    img_fft = torch.fft.fft2(image.detach().float())
    mag = torch.abs(img_fft)

    fy = torch.fft.fftfreq(H, device=image.device)
    fx = torch.fft.fftfreq(W, device=image.device)
    FY, FX = torch.meshgrid(fy, fx, indexing='ij')
    freq_r = torch.sqrt(FX ** 2 + FY ** 2)
    max_freq = freq_r.max()

    band_edges = torch.linspace(0, max_freq, n_bands + 1, device=image.device)
    energies = np.zeros(n_bands)

    for i in range(n_bands):
        mask = (freq_r >= band_edges[i]) & (freq_r < band_edges[i + 1])
        if mask.any():
            energies[i] = mag[:, :, mask].pow(2).sum().item()

    return energies
