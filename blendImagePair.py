import numpy as np
from scipy.ndimage import distance_transform_edt as bwdist


def blend_image_pair(wrapped_imgs, masks, wrapped_imgd, maskd, mode):
    Hs, Ws, Cs = wrapped_imgs.shape
    Hd, Wd, Cd = wrapped_imgd.shape

    assert (Hs == Hd) and (Ws == Wd) and (Cs == Cd)

    assert wrapped_imgs.dtype == wrapped_imgd.dtype
    assert wrapped_imgs.dtype in [np.uint8, np.float32, np.float64]

    out_img = np.zeros((Hs, Ws, Cs), dtype=np.float64)
    input_type = wrapped_imgs.dtype

    # convert to float64 to avoid overflow/underflow when multiplying with
    # the weighted mask
    wrapped_imgs = wrapped_imgs.astype(np.float64)
    wrapped_imgd = wrapped_imgd.astype(np.float64)

    binary_mask_s = masks > 0
    binary_mask_d = maskd > 0

    for c in range(Cs):
        channel_out = np.zeros((Hs, Ws), dtype=np.float64)
        S = wrapped_imgs[:, :, c]
        D = wrapped_imgd[:, :, c]
        if mode == "overlay":
            # s first, then d overwrites s wherever there is overlap.
            channel_out[binary_mask_s] = S[binary_mask_s]
            channel_out[binary_mask_d] = D[binary_mask_d]
        elif mode == "blend":
            # Create a smooth transition between the two images
            # Use horizontal position to create blending weights
            height, width = S.shape
            
            # Create horizontal blending weights
            # Left side favors source, right side favors destination
            x_coords = np.linspace(0, 1, width)
            
            # Create smooth transition weights
            weight_s = np.zeros_like(S, dtype=np.float64)
            weight_d = np.zeros_like(D, dtype=np.float64)
            
            # For source image: weight decreases from left to right
            weight_s = np.tile(1 - x_coords, (height, 1))
            weight_s = np.where(binary_mask_s, weight_s, 0)
            
            # For destination image: weight increases from left to right  
            weight_d = np.tile(x_coords, (height, 1))
            weight_d = np.where(binary_mask_d, weight_d, 0)
            
            # Normalize weights
            total_weight = weight_s + weight_d
            total_weight = np.where(total_weight > 0, total_weight, 1.0)
            
            norm_weight_s = weight_s / total_weight
            norm_weight_d = weight_d / total_weight
            
            # Blend using normalized weights
            blended_channel = (
                norm_weight_s * S + 
                norm_weight_d * D
            )
            
            # Handle areas where only one mask is valid
            only_s = binary_mask_s & (~binary_mask_d)
            only_d = binary_mask_d & (~binary_mask_s)
            blended_channel[only_s] = S[only_s]
            blended_channel[only_d] = D[only_d]

            channel_out = blended_channel
        out_img[:, :, c] = channel_out

    # convert out_img to right type
    if input_type == np.uint8:
        out_img = np.clip(np.round(out_img), 0, 255).astype(np.uint8)
    elif input_type == np.float32:
        out_img = out_img.astype(np.float32)

    return out_img
