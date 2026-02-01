import cv2
import numpy as np

class Visualizer:
    """
    Module 10: Visualization
    Draws analysis results, overlays, and state information on frames.
    """
    def __init__(self):
        self.colors = {
            "NORMAL": (0, 255, 0),   # Green
            "WARNING": (0, 255, 255), # Yellow
            "DISTRESS": (0, 0, 255)  # Red
        }
        
    def draw(self, frame, state, conf, detector_results, flow_map, density_map):
        """
        Composite visualization.
        """
        # 1. Base frame is typically BGR
        vis = frame.copy()
        
        # 2. Draw Skeletons (from detector results object)
        # detector_results is the YOLO result object which has a plot() method
        # But plot() returns a new array. We can use it as base.
        if detector_results is not None:
             vis = detector_results.plot() # Draws boxes and keypoints
             
        # 3. Draw Flow arrows (sparse) or overlay divergence heatmap
        # For clutter reduction, let's just write stats text
        
        # 4. Draw State & Confidence
        color = self.colors.get(state, (255, 255, 255))
        
        # Top banner
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 40), (0,0,0), -1)
        text = f"STATUS: {state} | AIS CONF: {conf:.2f}"
        cv2.putText(vis, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # 5. Picture-in-Picture: Density Map (Top Right)
        if density_map is not None:
            # Normalize to 0-255
            d_norm = cv2.normalize(density_map, None, 0, 255, cv2.NORM_MINMAX)
            d_color = cv2.applyColorMap(d_norm.astype(np.uint8), cv2.COLORMAP_JET)
            
            # Resize small
            thumb_h = 100
            thumb_w = int(thumb_h * (density_map.shape[1] / density_map.shape[0]))
            thumb = cv2.resize(d_color, (thumb_w, thumb_h))
            
            vis[0:thumb_h, vis.shape[1]-thumb_w:vis.shape[1]] = thumb
            cv2.rectangle(vis, (vis.shape[1]-thumb_w, 0), (vis.shape[1], thumb_h), (255,255,255), 1)
        
        return vis

if __name__ == "__main__":
    vis = Visualizer()
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    out = vis.draw(img, "NORMAL", 0.1, None, None, np.random.rand(48, 64))
    # cv2.imshow("Vis", out)
    # cv2.waitKey(1)
