import numpy as np
from computeHomography import compute_homography
from applyHomography import apply_homography


def run_ransac(Xs, Xd, ransac_n, eps):
    num_pts = Xs.shape[0]
    pts_id = np.arange(num_pts)
    inliers_id = np.array([])
    H = np.eye(3)  # H placeholder

    for iter in range(ransac_n):
        # ---------------------------
        # START ADDING YOUR CODE HERE
        # ---------------------------
        
        # Randomly sample 4 points
        sample_ids = np.random.choice(pts_id, size=4, replace=False)
        
        # Compute homography from sample points
        H_candidate = compute_homography(Xs[sample_ids], Xd[sample_ids])
        
        # Project all points using the candidate homography
        projected_pts = apply_homography(H_candidate, Xs)
        
        # Compute errors using Euclidean distance
        errors = np.linalg.norm(projected_pts - Xd, axis=1)
        
        # Find inliers (points with error < eps)
        current_inliers = np.where(errors < eps)[0]
        
        # Update best model if this one has more inliers
        if len(current_inliers) > len(inliers_id):
            inliers_id = current_inliers
            H = H_candidate

        # ---------------------------
        # END ADDING YOUR CODE HERE
        # ---------------------------
        pass  # placeholder so for loop isn't empty.

    return inliers_id, H
