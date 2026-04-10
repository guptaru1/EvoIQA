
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
from iqa_metric_functions import fsim, vif_gain, vsi, patch_image
from helper_nss_functions import aggd_pdf, estimate_aggd_params, compute_nss_features, compute_nss_features_diff, to_numpy, add_keys_feature_dict


def haarpsi_with_nss(x: torch.Tensor, y: torch.Tensor, 
                     f_similarity: str = "dice", reduction: str = 'mean',
                     data_range: Union[int, float] = 1., scales: int = 3, subsample: bool = True,
                     c: float = 30.0, alpha: float = 4.2) -> Tuple[torch.Tensor, Dict]:
    _validate_input([x, y], dim_range=(4, 4), data_range=(0, data_range))

    kernel_size = 2 ** (scales + 1)
    if x.size(-1) < kernel_size or x.size(-2) < kernel_size:
        raise ValueError(f'Input size {x.size()} too small for kernel size {kernel_size}')

    x = x / float(data_range) * 255
    y = y / float(data_range) * 255

    num_channels = x.size(1)

    x_yiq = rgb2yiq(x) if num_channels == 3 else x
    y_yiq = rgb2yiq(y) if num_channels == 3 else y

    if subsample:
        pad = [0, max(x.shape[2] % 2, x.shape[3] % 2), 0, max(x.shape[2] % 2, x.shape[3] % 2)]
        x_yiq = F.avg_pool2d(F.pad(x_yiq, pad), kernel_size=2, stride=2)
        y_yiq = F.avg_pool2d(F.pad(y_yiq, pad), kernel_size=2, stride=2)

    #Computes Haar wavelet coefficients
    gain_maps = vif_gain(x=x,y=y)

    coefficients_x, coefficients_y = [], []
    for scale in range(scales):
        ksize = 2 ** (scale + 1)
        h_filter = haar_filter(ksize, dtype=x.dtype, device=x.device)
        diag45 = 0.5 * (h_filter + h_filter.transpose(-1,-2))
        diag135 = 0.5 * (h_filter - h_filter.transpose(-1,-2))
        kernels = torch.stack([h_filter, h_filter.transpose(-1, -2), diag45])
        pad = [ksize // 2 - 1, ksize // 2, ksize // 2 - 1, ksize // 2]
        coeff_x = F.conv2d(F.pad(x_yiq[:, :1], pad), kernels)
        coeff_y = F.conv2d(F.pad(y_yiq[:, :1], pad), kernels)
        coefficients_x.append(coeff_x)
        coefficients_y.append(coeff_y)

    coefficients_x = torch.cat(coefficients_x, dim=1)
    coefficients_y = torch.cat(coefficients_y, dim=1)

    # Weight-map from the largest-scale wavelet
    #print(coefficients_x.shape)
    #coefficents x shape with 4 orientations -> 12, last scale : 2 * 4 = 8 index
    #looking at 3 orientations right now
    weights = torch.max(torch.abs(coefficients_x[:, 6:]), torch.abs(coefficients_y[:, 6:]))
    #print("Shape of the weights", weights.shape)

    # Dictionary to store NSS features 
    nss_features = {k: [] for k in ['orientation', 'scale']}    
    for k in ['a', 'b', 'mean', 'std', 'kurtosis', 'skewness']:
        for k_ in ["", "_map"]:  # "" means from x and y differences
            nss_features[k + k_] = []

    sim_map = []
    #tensor of shape N * 3 * 6 where 3 is the orientations and 6 is the params of the aggd
    #number of orientations is 3 - 45, horizontal, vertical
    for orientation in range(3):
        magnitude_x = torch.abs(coefficients_x[:, (orientation, orientation + 2)])
        magnitude_y = torch.abs(coefficients_y[:, (orientation, orientation + 2)])

        if f_similarity == "dice":
            sim = similarity_map(magnitude_x, magnitude_y, constant=c).sum(dim=1, keepdims=True) / 2
            sim_map.append(sim)

            
        # Compute differences between x and y NSS features 
        for scale in range(2):
            nss_features["orientation"].append(orientation)
            nss_features["scale"].append(scale)
            compute_nss_features_diff(
                to_numpy(magnitude_x[:, scale]), to_numpy(magnitude_y[:, scale]), label="", nss_dict=nss_features
            )

        #PATCH WISE WEIGHTING FUNCTIONS FOR SIMILARITY MAPS
        ##COMMENTING OUT THIS CODE 
            
        #approach simple : multiply map with the weights
        # weighted_sim_map = weights[:,orientation,:,:] * sim_map[-1]
        
        # weighted_sim_patches = patch_image(weighted_sim_map) #last added sim_map shape

        # #print("Shape of weighted sim_map", weighted_sim_patches.shape)
        # sim_patches = weighted_sim_patches.transpose(0, 2)
        # sim_patches = sim_patches.squeeze(1)
        # #print("Shape of weighted sim_map", sim_patches.shape)

        # def sim_map_patch_stats(sim_map):
        #     patch_features = []
        #     for i in range(sim_patches.shape[0]):  # sim_patches: [num_patches, 4096]
        #         stats = compute_nss_features(to_numpy(sim_patches[i,:]), label=f"{i}_map", nss_dict=None)
        #         patch_features.append(stats)
        #     for key in patch_features[0].keys():
        #         values = np.array([pf[key] for pf in patch_features])  # collect per-patch
        #         #print()
        #         nss_features[key+"_map"].append(np.mean(values))
                #print("The feature is the key", key)
                #print("Successfully computed for one feature", np.mean(values), values)
            #print(nss_features)

        #sim_map_patch_stats(weighted_sim_patches)
        
        # ####WEIGHTING PATCH WISE FEATURES
        ### apply patch wise weighting after calculating stats
        # patch_features = []
        # #print("adi", sim_patches.shape[0])
        # for i in range(sim_patches.shape[0]):  # sim_patches: [num_patches, 4096]
        #     stats = compute_nss_features(to_numpy(sim_patches[i,:]), label=f"{i}_map", nss_dict=None)
        #     patch_features.append(stats)
        # #patch_imporatance = weights_patch.mean(dim=1)#for each patch, have one val
        # T = 0.3 # lower = peakier weights, higher = flatter
        # patch_importance = torch.softmax(weights_patch.mean(dim=1) / T, dim=0)  
        # patch_importance = patch_importance / patch_importance.sum()
        # # Aggregate with weights
        # #print("PATCH AGGD FEATURES")
        # #print(len(patch_features))
        # #print(patch_importance)
        
        # for key in patch_features[0].keys():
        #     values = np.array([pf[key] for pf in patch_features])  # collect per-patch
        #     print()
        #     nss_features[key+"_map"].append(np.sum(values * patch_importance.numpy()))
        #print("Successfully computed for one image")
        #print(nss_features)

        #compute_nss_features(to_numpy(sim_map[-1]), label="_map", nss_dict=nss_features) 
    
    # If color channel is present
    if num_channels == 3:
        pad = [0, 1, 0, 1]
        x_yiq = F.pad(x_yiq, pad)
        y_yiq = F.pad(y_yiq, pad)
        coeff_x_iq = torch.abs(F.avg_pool2d(x_yiq[:, 1:], kernel_size=2, stride=1))
        coeff_y_iq = torch.abs(F.avg_pool2d(y_yiq[:, 1:], kernel_size=2, stride=1))
        weights = torch.cat([weights, weights.mean(dim=1, keepdim=True)], dim=1)

        if f_similarity == "dice":
            sim = similarity_map(coeff_x_iq, coeff_y_iq, constant=c).sum(dim=1, keepdim=True) / 2
            sim_map.append(sim)
        elif f_similarity == "ssim":
            sim = ssim_weighted(coeff_x_iq, coeff_y_iq, full=False, size_average=False)
            sim = pad_image_to_size(sim, coeff_x_iq.shape[-2], coeff_x_iq.shape[-1], fill_value=0)        
            sim_map.append(sim.mean(1))        

        # Adds NSS features for color 
        for key in ['a', 'b', 'mean', 'std', 'kurtosis', 'skewness']:
            nss_features[f'{key}_c'] = []
            nss_features[f'{key}_cmap'] = []

        compute_nss_features_diff(to_numpy(coeff_x_iq), to_numpy(coeff_y_iq), label='_c', nss_dict=nss_features)
        compute_nss_features(to_numpy(sim_map[-1] * weights[:, -1:, ...]), label='_cmap', nss_dict=nss_features)


    #Add in nss features for gain map from vif
    for key in ['a', 'b', 'mean', 'std', 'kurtosis', 'skewness']:
           nss_features[f'{key}_vif_gmap'] = []
    for vifgain_map_per_scale in gain_maps:
       compute_nss_features(to_numpy(vifgain_map_per_scale), label='_vif_gmap', nss_dict=nss_features)


    #Add in nss features from vsi
    vsi_maps = vsi(x=x,y=y)
    for i in range(2):
        for key in ['a', 'b', 'mean', 'std', 'kurtosis', 'skewness']:
            nss_features[f'{key}_{i}_vsi_gmap'] = []
    for i, vsi_map in enumerate(vsi_maps):
      compute_nss_features(to_numpy(vsi_map), label=f'_{i}_vsi_gmap', nss_dict=nss_features)

    #Add in PC maps from fsim
    add_keys_feature_dict(nss_features, "fsim_pc_map")
    phase_congruency_map, pc_weighted_map = fsim(x=x, y=y)
    #converting to numpy could add extra weighting 
    compute_nss_features(to_numpy(phase_congruency_map), label=f'_fsim_pc_map', nss_dict=nss_features)
    
    #could visulaise what the weights and pc_max looks like


    if f_similarity == "dice":
        sim_map = torch.cat(sim_map, dim=1)
    elif f_similarity == "ssim":
        sim_map = torch.cat(sim_map, dim=0)[None, :, :, :, ]
    
    
    eps = torch.finfo(sim_map.dtype).eps
    score = (((sim_map * alpha).sigmoid() * weights).sum(dim=[1, 2, 3]) + eps) / \
            (torch.sum(weights, dim=[1, 2, 3]) + eps)
    score = (torch.log(score / (1 - score)) / alpha) ** 2

    #print("Just checking what the finall nss feature map looks like")
    #print(nss_features)
    return _reduce(score, reduction), nss_features

