# Walkthrough - Privacy-Preserving Crowd Distress Detection System

I have successfully built the highly modular, research-grade framework for detecting crowd distress using privacy-preserving computer vision and Artificial Immune Systems (AIS).

## Features Implemented

### 1. Vision Pipeline (`src/vision/`)
- **Ingestion**: Efficiently loads video streams or files (Module 1).
- **Pose Detection**: Uses YOLOv8-pose to extract functional skeletons without retaining facial features (Module 2).
- **Density**: Grid-based counting + Gaussian KDE heatmaps (Module 3).
- **Flow Analysis**: Optical flow and divergence calculation for panic detection (Module 4).
- **Behavior**: Tracks stability and variance of keypoints (Module 5).

### 2. Multi-Modal Fusion (`src/audio/`, `src/ais/`)
- **Audio Simulation**: Simulates spectral flux/RMS energy when hardware is absent (Module 6).
- **Feature Fusion**: Normalizes and combines 6 distinct features (Density, Peak, Divergence, Chaos, Instability, Audio) into a single vector (Module 7).

### 3. Artificial Immune System (`src/ais/`)
- **NSA Core**: Implements Negative Selection Algorithm (Module 8).
- **Detectors**: Generates "non-self" detectors that cover the anomalous feature space.
- **Evolution**: Genetic Algorithm optimizer structure for tuning thresholds (Module 9).

### 4. Decision & Logic (`src/decision/`)
- **FSM**: Finite State Machine ensuring stable state transitions (NORMAL -> WARNING -> DISTRESS) (Module 10).
- **Visualization**: Professional overlay of state, confidence, and skeletal/flow analysis.

## Verification

I verified the system by generating a synthetic test video (`data/test_video.mp4`) containing simulated crowd movement and running the full pipeline.

### Steps to Run
1. **Generate Data (Optional)**:
   ```bash
   python generate_dummy_video.py
   ```
2. **Run System**:
   - On Test Video:
     ```bash
     python -m src.main --source data/test_video.mp4 --display
     ```
   - On YouTube Video:
     ```bash
     python -m src.main --source "https://youtu.be/VIDEO_ID" --display
     ```
   - **Simulate Distress Scenario** (Synthetic Stampede):
     ```bash
     python generate_distress.py
     python -m src.main --source data/distress_simulation.mp4 --display
     ```

### Results
The system successfully initializes the YOLO model, generates AIS detectors, and processes frames. The console outputs state transitions based on the simulated feature vectors.

> [!NOTE]
> Run `python -m src.main --help` to see available options.
