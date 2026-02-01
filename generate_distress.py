import cv2
import numpy as np
import os
import random

def create_distress_video(filename="data/distress_simulation.mp4", duration=10):
    width, height = 640, 480
    fps = 30
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    if not os.path.exists("data"):
        os.makedirs("data")
        
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    
    print(f"Generating {duration}s distress simulation at {filename}...")
    
    # Simulate 50 "people" (circles)
    people = []
    for _ in range(50):
        people.append({
            "x": random.randint(0, width),
            "y": random.randint(0, height),
            "vx": random.uniform(-15, 15), # Fast chaotic movement
            "vy": random.uniform(-15, 15),
            "color": (random.randint(100, 255), random.randint(100, 255), random.randint(100, 255))
        })
        
    for i in range(duration * fps):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # High density background texture (to trigger edge density)
        # Random noise
        noise = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
        frame = cv2.addWeighted(frame, 0.7, noise, 0.3, 0)
        
        # Add random lines for edge complexity (resembling crowd texture/features)
        for _ in range(20):
             pt1 = (random.randint(0, width), random.randint(0, height))
             pt2 = (random.randint(0, width), random.randint(0, height))
             cv2.line(frame, pt1, pt2, (100, 100, 100), 1)

        for p in people:
            # Update position (Chaotic)
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            
            # Bounce off walls
            if p["x"] < 0 or p["x"] > width: p["vx"] *= -1
            if p["y"] < 0 or p["y"] > height: p["vy"] *= -1
            
            # Draw "Person"
            cv2.circle(frame, (int(p["x"]), int(p["y"])), 15, p["color"], -1)
            
            # Jitter velocity for "Panic" behavior
            p["vx"] += random.uniform(-2, 2)
            p["vy"] += random.uniform(-2, 2)
            
            # Clamp velocity
            p["vx"] = max(min(p["vx"], 20), -20)
            p["vy"] = max(min(p["vy"], 20), -20)
            
        out.write(frame)
        
    out.release()
    print("Distress video generation complete.")

if __name__ == "__main__":
    create_distress_video()
