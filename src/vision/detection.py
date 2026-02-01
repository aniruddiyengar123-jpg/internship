from ultralytics import YOLO
import numpy as np
import cv2

class PoseDetector:
    """
    Module 2: Person Detection & Pose Estimation
    Uses YOLOv8-pose to detect humans and extract skeletal keypoints.
    """
    def __init__(self, model_path='yolov8n-pose.pt', conf_threshold=0.5):
        """
        Initialize the Pose Detector.
        """
        print(f"Loading YOLOv8-pose model from {model_path}...")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def detect(self, frame):
        """
        Detect poses in a frame.
        
        Args:
            frame (np.ndarray): Input image.
            
        Returns:
            list: List of skeletons. Each skeleton is an array of keypoints (x, y, conf).
            results: Raw YOLO results object.
        """
        results = self.model(frame, verbose=False, conf=self.conf_threshold)
        
        skeletons = []
        if results and len(results) > 0:
            # keypoints shape: (N, 17, 3) -> (num_persons, num_keypoints, [x, y, conf])
            if results[0].keypoints is not None and results[0].keypoints.shape[0] > 0:
                 # Ultralytics 8.1+ uses .data or .xy / .conf. .data is (N, 17, 3) generally.
                 # We'll use .data.cpu().numpy()
                 keypoints_data = results[0].keypoints.data.cpu().numpy()
                 skeletons = keypoints_data
        
        return skeletons, results[0]

    def draw_skeletons(self, frame, results):
        """
        Helper to draw skeletons on the frame using YOLO's built-in plotter.
        """
        return results.plot()

if __name__ == "__main__":
    # Test stub
    try:
        detector = PoseDetector()
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        # Draw a fake person?
        cv2.rectangle(img, (100, 100), (200, 300), (255, 255, 255), -1)
        
        skels, res = detector.detect(img)
        print(f"Detected {len(skels)} skeletons.")
        
        out_img = detector.draw_skeletons(img, res)
        # cv2.imshow("Test", out_img)
        # cv2.waitKey(1)
    except Exception as e:
        print(f"PoseDetector test error: {e}")
