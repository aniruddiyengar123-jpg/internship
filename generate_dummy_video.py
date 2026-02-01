import cv2
import numpy as np
import os

def create_dummy_video(filename="data/test_video.mp4", duration=5):
    width, height = 640, 480
    fps = 30
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    if not os.path.exists("data"):
        os.makedirs("data")
        
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    
    print(f"Generating {duration}s dummy video at {filename}...")
    for i in range(duration * fps):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Moving person-like shape
        t = i * 0.1
        cx = int(320 + 200 * np.sin(t))
        cy = int(240 + 100 * np.cos(t))
        cv2.circle(frame, (cx, cy), 30, (200, 200, 200), -1)
        cv2.circle(frame, (cx, cy-40), 10, (200, 200, 200), -1) 
        out.write(frame)
        
    out.release()
    print("Video generation complete.")

if __name__ == "__main__":
    create_dummy_video()
