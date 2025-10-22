import numpy as np
from applyHomography import apply_homography
from scipy.ndimage import map_coordinates


def backward_warp_img(src_img, resultToSrc_H, dest_canvas_width_height):
    src_height = src_img.shape[0]
    src_width = src_img.shape[1]
    src_channels = src_img.shape[2]
    dest_width = dest_canvas_width_height[0]
    dest_height = dest_canvas_width_height[1]

    result_img = np.zeros((dest_height, dest_width, src_channels), dtype=np.float64)
    mask = np.zeros((dest_height, dest_width), dtype=bool)

    # this is the overall region covered by result_img
    dest_X, dest_Y = np.meshgrid(np.arange(1, dest_width + 1),
                                 np.arange(1, dest_height + 1))

    # map result_img region to src_img coordinate system using the given homography
    src_pts = apply_homography(resultToSrc_H, np.column_stack(
        [dest_X.ravel(), dest_Y.ravel()]))
    src_X = src_pts[:, 0].reshape(dest_height, dest_width)
    src_Y = src_pts[:, 1].reshape(dest_height, dest_width)

    # ---------------------------
    # START ADDING YOUR CODE HERE
    # ---------------------------

    # Set 'mask' to the correct values based on src_pts.
    valid_mask = ((src_X >= 1) & (src_X <= src_width) &
                  (src_Y >= 1) & (src_Y <= src_height) &
                  np.isfinite(src_X) & np.isfinite(src_Y))
    mask = valid_mask

    if not np.any(mask):
        if src_img.dtype != np.float64:
            result_img = result_img.astype(src_img.dtype)
        return mask, result_img

    src_img_float = src_img.astype(np.float64)

    dest_coords = np.vstack([
        (src_Y[mask] - 1).ravel(),
        (src_X[mask] - 1).ravel()
    ])

    for c in range(src_channels):
        sampled_values = map_coordinates(
            src_img_float[:, :, c],
            dest_coords,
            order=1,
            mode='constant',
            cval=0.0
        )
        channel = result_img[:, :, c]
        channel[mask] = sampled_values
        result_img[:, :, c] = channel

    # convert to original dtype if needed
    if np.issubdtype(src_img.dtype, np.integer):
        result_img = np.clip(np.round(result_img), 0, 255).astype(src_img.dtype)
    else:
        result_img = result_img.astype(src_img.dtype)

    # ---------------------------
    # END YOUR CODE HERE
    # ---------------------------

    return mask, result_img
