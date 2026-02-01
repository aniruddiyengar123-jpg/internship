import cv2
import numpy as np

class CrowdFlowAnalyzer:
    """
    Module 4: Motion & Crowd Flow Analysis
    Calculates Optical Flow and Vector Divergence to detect panic/scattering.
    """
    def __init__(self, method='farneback'):
        self.prev_gray = None
        self.method = method
        
    def compute_flow(self, frame):
        """
        Compute dense optical flow.
        
        Args:
            frame (np.ndarray): Current frame (BGR or Gray).
            
        Returns:
            flow (np.ndarray): (H, W, 2) flow vectors (dx, dy).
            divergence (np.ndarray): Scalar divergence field.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is None:
            self.prev_gray = gray
            h, w = gray.shape
            return np.zeros((h, w, 2)), np.zeros((h, w))
        
        # Calculate Optical Flow
        # pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        
        self.prev_gray = gray
        
        # Calculate Divergence: dU/dx + dV/dy
        # flow is (y, x, 2) -> channel 0 is dx (u), channel 1 is dy (v)
        u = flow[..., 0]
        v = flow[..., 1]
        
        # Gradients
        du_dx = np.gradient(u, axis=1) # gradient along columns (x)
        dv_dy = np.gradient(v, axis=0) # gradient along rows (y)
        
        divergence = du_dx + dv_dy
        
        return flow, divergence
        
    def get_average_energy(self, flow):
        # Magnitude of flow vectors
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        return np.mean(mag)

if __name__ == "__main__":
    analyzer = CrowdFlowAnalyzer()
    # Test with dummy frames
    f1 = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.circle(f1, (50, 50), 10, (255, 255, 255), -1)
    
    f2 = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.circle(f2, (52, 52), 10, (255, 255, 255), -1) # Moved slightly
    
    analyzer.compute_flow(f1) # Init
    flow, div = analyzer.compute_flow(f2)
    
    print(f"Flow shape: {flow.shape}, Mean Mag: {analyzer.get_average_energy(flow)}")
