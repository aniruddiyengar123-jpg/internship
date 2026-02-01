import numpy as np
import cv2

class CrowdDensityEstimator:
    """
    Module 3: Crowd Density Estimation
    Calculates density maps using grid division and smoothing.
    """
    def __init__(self, width=640, height=480, grid_size=32):
        """
        Args:
            width (int): Frame width.
            height (int): Frame height.
            grid_size (int): Size of the grid cells in pixels.
        """
        self.width = width
        self.height = height
        self.grid_size = grid_size
        self.grid_rows = int(np.ceil(height / grid_size))
        self.grid_cols = int(np.ceil(width / grid_size))
        
    def check_density(self, skeletons):
        """
        Calculate density map from skeletons.
        
        Args:
            skeletons (list): List of keypoint arrays (N, 17, 3).
            
        Returns:
            grid_counts (np.ndarray): Raw counts per grid cell.
            density_map (np.ndarray): Smoothed density heatmap (0-1).
        """
        grid_counts = np.zeros((self.grid_rows, self.grid_cols), dtype=np.float32)
        
        # Collect centroids (use simple mean of visible keypoints or just hip center)
        # COCO Keypoints: 11=left_hip, 12=right_hip. 
        points = []
        for skel in skeletons:
            # skel is (17, 3) -> x, y, conf
            # Try to use hips for centroid (indices 11 and 12)
            # If not detected, use mean of all detected points
            
            valid_mask = skel[:, 2] > 0.3
            if np.sum(valid_mask) == 0:
                continue
            
            # Check hips
            hips = skel[[11, 12]]
            if np.all(hips[:, 2] > 0.3):
                centroid = np.mean(hips[:, :2], axis=0)
            else:
                # Mean of all valid
                valid_pts = skel[valid_mask]
                centroid = np.mean(valid_pts[:, :2], axis=0)
            
            cx, cy = centroid
            
            # Map to grid
            col = int(cx // self.grid_size)
            row = int(cy // self.grid_size)
            
            if 0 <= col < self.grid_cols and 0 <= row < self.grid_rows:
                grid_counts[row, col] += 1.0
                points.append((cx, cy))
                
        # Smoothing (simulated KDE via Gaussian Blur on the grid)
        # We blur the low-res grid, then resize to full size or keep low-res
        # Using a large kernel for 'influence'
        density_map = cv2.GaussianBlur(grid_counts, (0, 0), sigmaX=1.5)
        
        # Normalize to 0-1 relative to max expected density? 
        # Or just keep raw values. For heatmaps, usually normalized.
        
        return grid_counts, density_map

    def get_edge_density(self, frame):
        """
        Calculate global edge density as a fallback for high occlusion.
        
        Args:
            frame (np.ndarray): Input frame (BGR).
            
        Returns:
            float: Edge density (0-1).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Canny edge detection
        edges = cv2.Canny(gray, 100, 200)
        # Fraction of non-zero pixels
        edge_density = np.count_nonzero(edges) / (edges.size)
        return edge_density

if __name__ == "__main__":
    estimator = CrowdDensityEstimator()
    # Mock data: 5 random people
    # Create fake skeletons: (1, 17, 3)
    mock_skels = []
    for _ in range(5):
        # random position
        cx, cy = np.random.randint(0, 640), np.random.randint(0, 480)
        skel = np.zeros((17, 3))
        skel[:, 0] = cx
        skel[:, 1] = cy
        skel[:, 2] = 0.9
        mock_skels.append(skel)
        
    counts, dmap = estimator.check_density(mock_skels)
    print("Max density:", np.max(dmap))
