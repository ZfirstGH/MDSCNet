"""SCRL Fourier intervention reconstructed from paper Eqs. (2)-(5).

The unpublished original FFT/RNG implementation is unavailable. Real FFT
represents the independent bins of the DFT; irfft supplies their conjugates
so the reconstructed vibration signal remains real. No amplitude clipping,
absolute value after adding noise, or signal renormalization is introduced.
"""
import math
import torch


def amplitude_intervention(anchor, sigma):
    """Add N(0,sigma**2) to Fourier amplitude and keep the original phasor.

sigma is a standard deviation, not the variance or time-domain noise level.
Input and output share shape, floating dtype, device and last-axis length.
Signed perturbed amplitudes follow Eq. (4) even when A+noise < 0; clipping
would change the Gaussian intervention specified by the paper.
"""
    if not anchor.is_floating_point() or anchor.ndim == 0 or anchor.shape[-1] < 1:
        raise ValueError("amplitude intervention needs a nonempty real signal")
    if not math.isfinite(float(sigma)) or sigma < 0:
        raise ValueError("sigma must be a finite nonnegative standard deviation")
    spectrum = torch.fft.rfft(anchor, dim=-1, norm='backward')
    amplitude = spectrum.abs() + torch.randn_like(spectrum.real) * sigma
    perturbed = amplitude * torch.exp(1j * torch.angle(spectrum))
    return torch.fft.irfft(perturbed, n=anchor.shape[-1], dim=-1, norm='backward')
