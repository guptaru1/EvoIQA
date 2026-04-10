from scipy.special import gamma
from scipy.optimize import fminbound
from scipy.stats import kurtosis, skew
from scipy.stats import wasserstein_distance
import numpy as np
import torch
from scipy.stats import entropy, wasserstein_distance



def estimate_aggd_params(mscn_coeffs):
    """
    Estimate AGGD parameters and higher-order statistics from MSCN or wavelet coefficients.

    Parameters:
        mscn_coeffs (np.ndarray): 1D or 2D array of MSCN or wavelet coefficients.
                                  If the input is not flattened, it will be flattened internally.

    Returns:
        dict: A dictionary containing:
            - 'alpha': AGGD shape parameter
            - 'avg_sigma_squared': average of left and right variances
            - 'mean': mean of coefficients
            - 'std': standard deviation
            - 'kurtosis': kurtosis of distribution
            - 'skewness': skewness of distribution
    """
    # Flatten input if not already 1D
    if len(mscn_coeffs.shape) > 1:
        flat_data = mscn_coeffs.flatten()
    else:
        flat_data = mscn_coeffs

    # Split coefficients into negative and positive
    pos_coeffs = flat_data[flat_data >= 0]
    neg_coeffs = flat_data[flat_data < 0]

    # Estimate left and right standard deviations
    sigma_l = np.sqrt(np.sum(neg_coeffs ** 2) / len(neg_coeffs)) if len(neg_coeffs) > 0 else 0
    sigma_r = np.sqrt(np.sum(pos_coeffs ** 2) / len(pos_coeffs)) if len(pos_coeffs) > 0 else 0

    # Compute gamma ratio needed for alpha estimation
    gamma_ratio = (np.mean(np.abs(flat_data)))**2 / np.mean(flat_data**2)

    def func_to_minimize(alpha):
        r = (gamma(2/alpha)**2) / (gamma(1/alpha) * gamma(3/alpha))
        return (r - gamma_ratio)**2

    # Estimate alpha in a reasonable range
    alpha = fminbound(func_to_minimize, 0.2, 10.0, xtol=1e-5, disp=0)

    # Final estimated average variance
    avg_sigma_squared = (sigma_l**2 + sigma_r**2) / 2.0

    return alpha, avg_sigma_squared, np.mean(flat_data), np.std(flat_data), kurtosis(flat_data), skew(flat_data)

def to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def aggd_pdf(x, alpha, sigma_l, sigma_r):
    """Asymmetric Generalized Gaussian Distribution PDF."""
    beta_l = sigma_l * np.sqrt(gamma(1/alpha) / gamma(3/alpha))
    beta_r = sigma_r * np.sqrt(gamma(1/alpha) / gamma(3/alpha))
    Z = (beta_l + beta_r) * gamma(1/alpha)
    coeff = alpha / (2 * Z)

    pdf = np.where(
        x < 0,
        coeff * np.exp(-(np.abs(x)/beta_l)**alpha),
        coeff * np.exp(-(x/beta_r)**alpha)
    )
    return pdf


def compute_nss_features_diff(x: np.ndarray, y: np.ndarray, label: str, nss_dict: dict, distance='KL'):
    a_x, b_x, mu_x, sigma_x, kurtosis_x, skew_x = estimate_aggd_params(x)
    a_y, b_y, mu_y, sigma_y, kurtosis_y, skew_y = estimate_aggd_params(y)

    def compute_dist(val_x, val_y):
        if distance == 'L2':  # squared difference (your current default)
            return ((val_x - val_y) ** 2).item()
        elif distance == 'W':  # Wasserstein distance
            return wasserstein_distance([val_x], [val_y])
        elif distance == 'KL':
            grid_min = min(x.min(), y.min())
            grid_max = max(x.max(), y.max())
            grid = np.linspace(grid_min, grid_max, 200)

            pdf_x = aggd_pdf(grid, a_x, np.sqrt(b_x), np.sqrt(b_x))
            pdf_y = aggd_pdf(grid, a_y, np.sqrt(b_y), np.sqrt(b_y))

            # normalize PDFs
            pdf_x /= pdf_x.sum()
            pdf_y /= pdf_y.sum()
            #X IS REF AND Y IS DISTORTED
            dist_val = entropy(pdf_x + 1e-12, pdf_y + 1e-12) 
            return dist_val
         

    # store results
    nss_dict[f"a{label}"].append(compute_dist(a_x, a_y))
    nss_dict[f"b{label}"].append(compute_dist(b_x, b_y))
    nss_dict[f"mean{label}"].append(compute_dist(mu_x, mu_y))
    nss_dict[f"std{label}"].append(compute_dist(sigma_x, sigma_y))
    nss_dict[f"kurtosis{label}"].append(compute_dist(kurtosis_x, kurtosis_y))
    nss_dict[f"skewness{label}"].append(compute_dist(skew_x, skew_y))


def compute_nss_features(x: np.ndarray, label: str, nss_dict: dict):
    a, b, mu, sigma, kurtosis, skew = estimate_aggd_params(x)

    if nss_dict is not None:
        nss_dict[f"a{label}"].append(a.item())
        nss_dict[f"b{label}"].append(b.item())
        nss_dict[f"mean{label}"].append(mu.item())
        nss_dict[f"std{label}"].append(sigma.item())
        nss_dict[f"kurtosis{label}"].append(kurtosis.item())
        nss_dict[f"skewness{label}"].append(skew.item())    

    stats = {
        "a": a.item(),
        "b": b.item(),
        "mean": mu.item(),
        "std": sigma.item(),
        "kurtosis": kurtosis.item(),
        "skewness": skew.item(),
    }
    return stats

def add_keys_feature_dict(feature_dict, key_name):
    ''' 
    This function is used to add features to a given nss dict based on feature names 
    Here we will look at the diff features from the diff function
    '''
    for key in ['a', 'b', 'mean', 'std', 'kurtosis', 'skewness']:
           feature_dict[f'{key}_{key_name}'] = []
    return feature_dict