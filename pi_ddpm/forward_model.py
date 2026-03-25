"""
Forward model: PSF convolution matching casus/pi-ddpm.
Uses fftshift/ifftshift as in original TF code.
"""
import torch
import torch.nn as nn
import numpy as np


def generate_psf(shape, wavelength=525, na=1.49, pixel_size=32.5):
    """
    Generate widefield microscope PSF (Airy disk approximation).
    Returns: (1, 1, H, W) normalized PSF tensor
    """
    H, W = shape
    fy = np.fft.fftfreq(H, d=pixel_size)
    fx = np.fft.fftfreq(W, d=pixel_size)
    FY, FX = np.meshgrid(fy, fx, indexing='ij')
    freq_r = np.sqrt(FX ** 2 + FY ** 2)

    cutoff = na / wavelength
    otf = np.zeros_like(freq_r)
    mask = freq_r <= cutoff
    if mask.any():
        otf[mask] = 1.0 - freq_r[mask] / cutoff

    psf = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(otf))).real
    psf = psf ** 2
    psf = psf / (psf.sum() + 1e-8)

    return torch.tensor(psf, dtype=torch.float32).unsqueeze(0).unsqueeze(0)


class ForwardModel(nn.Module):
    """
    PSF convolution via FFT matching original forward_model_conv.
    Uses fftshift/ifftshift as in original TF code.
    """
    def __init__(self, psf=None, shape=(128, 128),
                 wavelength=525, na=1.49, pixel_size=32.5):
        super().__init__()
        self.wavelength = wavelength
        self.na = na
        self.pixel_size = pixel_size
        if psf is None:
            psf = generate_psf(shape, wavelength, na, pixel_size)
        self.register_buffer('psf', psf)
        # Cache for half-resolution PSF (used in physics gradient computation)
        self._psf_cache = {}

    def degrade(self, x):
        """
        Apply PSF convolution matching original TF code:
        ft_kernel = fftshift(fft2(ifftshift(kernel)))
        ft_img = fftshift(fft2(ifftshift(img)))
        out = fftshift(ifft2(ifftshift(ft_kernel * ft_img)))
        """
        # Get PSF at matching spatial size (cached for efficiency)
        H, W = x.shape[-2:]
        psf = self.psf
        if psf.shape[-2:] != (H, W):
            key = (H, W)
            if key not in self._psf_cache or self._psf_cache[key].device != x.device:
                self._psf_cache[key] = generate_psf(
                    (H, W), self.wavelength, self.na, self.pixel_size).to(x.device)
            psf = self._psf_cache[key]

        # Match original: fftshift(fft2(ifftshift(...)))
        psf_2d = psf[0, 0]
        x_2d = x[:, 0]  # (B, H, W)

        psf_shifted = torch.fft.ifftshift(psf_2d)
        ft_psf = torch.fft.fftshift(torch.fft.fft2(psf_shifted))

        x_shifted = torch.fft.ifftshift(x_2d, dim=(-2, -1))
        ft_x = torch.fft.fftshift(torch.fft.fft2(x_shifted), dim=(-2, -1))

        conv_ft = ft_psf * ft_x

        conv_shifted = torch.fft.ifftshift(conv_ft, dim=(-2, -1))
        out = torch.fft.fftshift(torch.fft.ifft2(conv_shifted), dim=(-2, -1))

        return torch.abs(out).unsqueeze(1)  # (B, 1, H, W), abs like original

    def forward(self, x):
        return self.degrade(x)
