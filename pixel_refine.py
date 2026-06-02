"""
pixel_refine.py
===============
Pixel-level anomaly map refinement module (inference-only, no training needed).

Three improvements over baseline:
  1. Learned multi-scale aggregation: weighted combination instead of simple sum
  2. Adaptive Gaussian smoothing: sigma/kernel tuned per anomaly intensity
  3. Morphological refinement: remove noise, sharpen boundaries
"""
import numpy as np
import torch
import torch.nn.functional as F
from kornia.filters import gaussian_blur2d
from kornia.morphology import opening, closing


def aggregate_multiscale(patch_preds_list, img_size, domain="Industrial",
                         scale_weights=None):
    """
    Replace simple sum with weighted multi-scale aggregation.

    Args:
        patch_preds_list: list of [B, L, 2] raw similarity tensors (before blur/resize)
        img_size: target size
        domain: "Industrial" or "Medical"
        scale_weights: [num_scales] tensor of learned weights, default = optimized heuristic

    Returns:
        refined_preds: [B, H, W] numpy array
    """
    num_scales = len(patch_preds_list)

    if scale_weights is None:
        if domain == "Industrial":
            scale_weights = torch.tensor([0.5, 0.8, 1.0, 1.2])
        else:
            scale_weights = torch.tensor([0.3, 0.6, 1.0, 1.0])
        scale_weights = scale_weights[:num_scales]
        scale_weights = scale_weights / scale_weights.sum()

    sigma = 1 if domain == "Industrial" else 1.5
    kernel_size = 7 if domain == "Industrial" else 9

    weighted_pred = None
    for i, patch_scores in enumerate(patch_preds_list):
        B, L, C = patch_scores.shape
        H = int(np.sqrt(L))
        pred = patch_scores.permute(0, 2, 1).view(B, C, H, H)
        assert C == 2
        pred = (pred[:, 1] + 1 - pred[:, 0]) / 2

        pred = gaussian_blur2d(
            pred.unsqueeze(1), (kernel_size, kernel_size), (sigma, sigma)
        )
        pred = F.interpolate(pred, size=img_size, mode="bilinear", align_corners=True)

        w = scale_weights[i].item()
        if weighted_pred is None:
            weighted_pred = w * pred
        else:
            weighted_pred = weighted_pred + w * pred

    return weighted_pred.squeeze(1).cpu().numpy()


def adaptive_smooth(anomaly_map, base_sigma=1.0, sharp_sigma=0.5, threshold=0.6):
    """
    Apply stronger smoothing to low-confidence regions, less smoothing to
    high-confidence regions. This preserves sharp boundaries around real defects
    while suppressing false-positive noise.

    Args:
        anomaly_map: [B, H, W] numpy array, normalized to [0, 1]
        base_sigma: sigma for low-confidence regions
        sharp_sigma: sigma for high-confidence regions
        threshold: above this, use sharp_sigma
    """
    B, H, W = anomaly_map.shape
    refined = np.zeros_like(anomaly_map)

    for b in range(B):
        am = anomaly_map[b]
        am_tensor = torch.from_numpy(am).float().unsqueeze(0).unsqueeze(0)

        blurred_base = gaussian_blur2d(am_tensor, (7, 7), (base_sigma, base_sigma))
        blurred_sharp = gaussian_blur2d(am_tensor, (3, 3), (sharp_sigma, sharp_sigma))

        mask = (am > threshold).astype(np.float32)
        mask_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)
        mask_t = gaussian_blur2d(mask_t, (5, 5), (1.0, 1.0))
        mask_t = mask_t.clamp(0, 1)

        result = mask_t * blurred_sharp + (1 - mask_t) * blurred_base
        refined[b] = result.squeeze().numpy()

    return refined


def morphological_refine(anomaly_map, kernel_size=5):
    """
    Apply morphological opening (remove small FP) then closing (fill small gaps).
    Operates on the anomaly map to clean up noise without affecting large anomaly
    regions.

    Args:
        anomaly_map: [B, H, W] numpy array
        kernel_size: morphological kernel size
    """
    device = 'cpu'
    am = torch.from_numpy(anomaly_map).float().unsqueeze(1).to(device)
    kernel = torch.ones(kernel_size, kernel_size, device=device)

    am = opening(am, kernel)
    am = closing(am, kernel)

    return am.squeeze(1).numpy()


def refine_pixel_predictions(preds, percentile_norm=True):
    """
    Full pixel refinement pipeline applied after predictions.

    Args:
        preds: [N, H, W] raw anomaly map (numpy)
        percentile_norm: if True, use percentile-based normalization instead of
                        min-max to reduce outlier sensitivity

    Returns:
        refined: [N, H, W] refined anomaly map
    """
    if percentile_norm and preds.size > 0:
        low = np.percentile(preds, 1)
        high = np.percentile(preds, 99.5)
        if high > low:
            preds = np.clip(preds, low, high)
            preds = (preds - low) / (high - low)

    preds = adaptive_smooth(preds, base_sigma=1.2, sharp_sigma=0.3, threshold=0.5)

    preds = morphological_refine(preds, kernel_size=3)

    return preds


if __name__ == "__main__":
    B, H, W = 2, 518, 518
    dummy = np.random.rand(B, H, W).astype(np.float32)

    out = refine_pixel_predictions(dummy)
    assert out.shape == (B, H, W)
    print(f"refine_pixel_predictions: shape OK {out.shape}")

    L = 37 * 37
    preds_list = [100.0 * torch.randn(B, L, 2) for _ in range(4)]
    agg = aggregate_multiscale(preds_list, img_size=H, domain="Industrial")
    assert agg.shape == (B, H, W)
    print(f"aggregate_multiscale: shape OK {agg.shape}")

    print("pixel_refine self-test passed")
