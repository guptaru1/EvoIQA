
from scipy.special import gamma
from scipy.optimize import fminbound
from scipy.stats import kurtosis, skew
from scipy.stats import wasserstein_distance
import functools
from typing import Optional, Union, Tuple, Dict

import torch
import torch.nn.functional as F
from torch.nn.functional import avg_pool2d, interpolate, pad
from torch.nn.modules.loss import _Loss

from piq.utils import _validate_input, _reduce
from piq.functional import similarity_map, rgb2yiq, haar_filter, gaussian_filter
from piq.functional import rgb2lhm, gradient_map, similarity_map, prewitt_filter, pow_for_complex, rgb2lmn
from piq.utils import _validate_input, _reduce
from scipy.stats import entropy, wasserstein_distance
from piq.fsim import _construct_filters, _phase_congruency


def fsim(x: torch.Tensor, y: torch.Tensor, reduction: str = 'mean',
         data_range: Union[int, float] = 1.0, chromatic: bool = True,
         scales: int = 4, orientations: int = 4, min_length: int = 6,
         mult: int = 2, sigma_f: float = 0.55, delta_theta: float = 1.2,
         k: float = 2.0):
    '''
    This function is used to compute the phase congreuncy maps which provide a higher weightage or focus 
    Assumes the human eye notices features at points where the fourier components are maximal in phase

    '''
    kernel_size = max(1, round(min(x.shape[-2:]) / 256))
    x = torch.nn.functional.avg_pool2d(x, kernel_size)
    y = torch.nn.functional.avg_pool2d(y, kernel_size)

    num_channels = x.size(1)
    T1 = 0.85
    # Convert RGB to YIQ color space https://en.wikipedia.org/wiki/YIQ
    if num_channels == 3:
        x_yiq = rgb2yiq(x)
        y_yiq = rgb2yiq(y)

        x_lum = x_yiq[:, : 1]
        y_lum = y_yiq[:, : 1]

        x_i = x_yiq[:, 1:2]
        y_i = y_yiq[:, 1:2]
        x_q = x_yiq[:, 2:]
        y_q = y_yiq[:, 2:]
    filters = _construct_filters(x_lum, scales, orientations, min_length, mult, sigma_f, delta_theta)

    # Compute phase congruency maps
    pc_x = _phase_congruency(x_lum, filters=filters, scales=scales, orientations=orientations, k=k)
    pc_y = _phase_congruency(y_lum, filters=filters, scales=scales, orientations=orientations, k=k)

    PC = similarity_map(pc_x, pc_y, T1) #similarity map of PC
    pc_map = torch.where(pc_x > pc_y, pc_x, pc_y)
    #weighting map giving higher weightage to the more distorted inputs
    return (pc_map, PC)
   


def vsi(x: torch.Tensor, y: torch.Tensor, 
        c1: float = 1.27, c2: float = 386, c3: float = 130, alpha: float = 0.4, beta: float = 0.02,
        omega_0: float = 0.021, sigma_f: float = 1.34, sigma_d: float = 145, sigma_c: float = 0.001) -> torch.Tensor:

    #visual saliency function
    # vs_x = sdsp(x, data_range=255, omega_0=omega_0,
    #             sigma_f=sigma_f, sigma_d=sigma_d, sigma_c=sigma_c)
    # vs_y = sdsp(y, data_range=255, omega_0=omega_0, sigma_f=sigma_f,
    #             sigma_d=sigma_d, sigma_c=sigma_c)

    # Convert to LMN colour space
    x_lmn = rgb2lmn(x)
    y_lmn = rgb2lmn(y)

    # Averaging image if the size is large enough
    kernel_size = max(1, round(min(x.size()[-2:]) / 256))
    padding = kernel_size // 2

    if padding:
        upper_pad = padding
        bottom_pad = (kernel_size - 1) // 2
        pad_to_use = [upper_pad, bottom_pad, upper_pad, bottom_pad]
        mode = 'replicate'
        #vs_x = pad(vs_x, pad=pad_to_use, mode=mode)
        #vs_y = pad(vs_y, pad=pad_to_use, mode=mode)
        x_lmn = pad(x_lmn, pad=pad_to_use, mode=mode)
        y_lmn = pad(y_lmn, pad=pad_to_use, mode=mode)

    #vs_x = avg_pool2d(vs_x, kernel_size=kernel_size)
    #vs_y = avg_pool2d(vs_y, kernel_size=kernel_size)

    x_lmn = avg_pool2d(x_lmn, kernel_size=kernel_size)
    y_lmn = avg_pool2d(y_lmn, kernel_size=kernel_size)

    # Calculate gradient map
    sch_filter = scharr_filter(device=x_lmn.device, dtype=x_lmn.dtype)
    kernels = torch.stack([sch_filter, sch_filter.transpose(1, 2)])
    gm_x = gradient_map(x_lmn[:, :1], kernels)
    gm_y = gradient_map(y_lmn[:, :1], kernels)

    # Calculate all similarity maps
    s_gm = similarity_map(gm_x, gm_y, c2)

    #vs_max = torch.max(vs_x, vs_y)
    ##print("Shape of the vs_max", vs_max)
    #print("Shape oafter multiplying the visual salient regions with grad", (s_gm * vs_max).shape)
    s_m = similarity_map(x_lmn[:, 1:2], y_lmn[:, 1:2], c3)
    s_n = similarity_map(x_lmn[:, 2:], y_lmn[:, 2:], c3)
    #combine into one 
    s_m_n_avg = (s_m + s_n)/2.0

    return [ s_m_n_avg, s_gm]





def vif_gain(x, y, sigma_n_sq: float = 2.0,
          gaussian_sigma_factor: int = 5):
    num_channels = x.size(1)
    if num_channels == 3:
        x = 0.299 * x[:, 0, :, :] + 0.587 * x[:, 1, :, :] + 0.114 * x[:, 2, :, :]
        y = 0.299 * y[:, 0, :, :] + 0.587 * y[:, 1, :, :] + 0.114 * y[:, 2, :, :]

    
    x = x[:, None, :, :]
    y = y[:, None, :, :]

    # Constant for numerical stability
    EPS = 1e-8
    gain_maps = []
    for scale in range(3,4):
        kernel_size = 2 ** (3 - scale) + 1
        kernel = gaussian_filter(kernel_size, sigma=kernel_size / gaussian_sigma_factor, device=x.device, dtype=x.dtype)
        kernel = kernel.view(1, 1, kernel_size, kernel_size)

        if scale > 0:
            # Convolve and downsample
            x = F.conv2d(x, kernel)[:, :, ::2, ::2]  # valid padding
            y = F.conv2d(y, kernel)[:, :, ::2, ::2]  # valid padding

        mu_x, mu_y = F.conv2d(x, kernel), F.conv2d(y, kernel)  # valid padding
        mu_x_sq, mu_y_sq, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y

        # Good
        sigma_x_sq = F.conv2d(x ** 2, kernel) - mu_x_sq
        sigma_y_sq = F.conv2d(y ** 2, kernel) - mu_y_sq
        sigma_xy = F.conv2d(x * y, kernel) - mu_xy

        sigma_x_sq = torch.relu(sigma_x_sq)
        sigma_y_sq = torch.relu(sigma_y_sq)

        g = sigma_xy / (sigma_y_sq + EPS)
        sigma_v_sq = sigma_x_sq - g * sigma_xy

        g = torch.where(sigma_y_sq >= EPS, g, torch.zeros_like(g))
        sigma_v_sq = torch.where(sigma_y_sq >= EPS, sigma_v_sq, sigma_x_sq)
        sigma_y_sq = torch.where(sigma_y_sq >= EPS, sigma_y_sq, torch.zeros_like(sigma_y_sq))

        g = torch.where(sigma_x_sq >= EPS, g, torch.zeros_like(g))
        sigma_v_sq = torch.where(sigma_x_sq >= EPS, sigma_v_sq, torch.zeros_like(sigma_v_sq))

        sigma_v_sq = torch.where(g >= 0, sigma_v_sq, sigma_x_sq)
        gain_maps.append(torch.relu(g))

        return gain_maps
    


def patch_image(tensor, patch_size=64, stride=64):
    #print("Shape of tensor", tensor.shape)
    #B, H, W = tensor.shape
    #patches = tensor.unfold(1, patch_size, stride).unfold(2, patch_size, stride)
    patches = F.unfold(tensor, kernel_size=patch_size, stride=stride)
    #print("Patches shape using F", patches.shape)
    patches = patches.transpose(0,1)
    #Shape after transposing is 1, 12, 4096 = num_patches, patch_size * patch_size
    #print("Shape of patches after transposing", patches.shape)
    return patches
