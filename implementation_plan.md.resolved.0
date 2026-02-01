# Implementation Plan - Privacy-Preserving Crowd Distress Detection System

## Goal Description
Build a modular, privacy-preserving AI system to detect crowd distress using computer vision and Artificial Immune Systems (AIS). The system analyzes video feeds to extract features (pose, density, flow) without retaining identity, fuses them with simulated audio data, and uses an AIS-based anomaly detection mechanism optimized by evolutionary algorithms.

## User Review Required
> [!IMPORTANT]
> - **Hardware Requirements**: YOLOv8 and optical flow can be computationally expensive. CPU-only inference might be slow.
> - **Data Source**: We will use a mock video file or webcam if available for testing Module 1.
> - **Audio Data**: Since this is "simulation without hardware," audio features will be simulated or loaded from pre-processed files.

## Proposed Changes

### Project Structure
Root directory will contain `src/` for source code, `data/` for inputs, and `tests/` for verification.

### Dependencies
`requirements.txt` will include:
- `ultralytics` (YOLOv8)
- `opencv-python`
- `numpy`, `scipy`, `pandas`
- `scikit-learn` (for some metrics/utils)
- `deap` or custom code for Evolutionary Algorithms

### Module Implementation Details

#### Core Pipeline (`src/pipeline.py`)
- Orchestrates the flow of data between modules.

#### Vision Modules (`src/vision/`)
- `ingestion.py`: Video loader and pre-processor (Module 1).
- `detection.py`: YOLOv8-pose wrapper, extracting keypoints (Module 2).
- `density.py`: Grid-based density estimation (Module 3).
- `flow.py`: Optical flow and divergence calc (Module 4).
- `behavior.py`: Pose stability analysis (Module 5).

#### Audio Module (`src/audio/`)
- `simulation.py`: Mock audio feature generator (Module 6).

#### AIS & Optimization (`src/ais/`)
- `feature_fusion.py`: Normalization and weighted fusion of features (Module 7).
- `immune_system.py`: NSA/Clonal Selection implementation (Module 8).
- `evolution.py`: GA/DE optimizer for AIS parameters (Module 9).

#### Decision & Output (`src/decision/`)
- `fsm.py`: Finite State Machine for distress levels (Module 10).
- `visualizer.py`: Overlay results on video frames.

## Verification Plan

### Automated Tests
- Unit tests for each module (e.g., verifying density calc on a blank grid, AIS detector generation).
- Integration test running the full pipeline on a short dummy video or black frames to ensure no crashes.

### Manual Verification
- Run `main.py` specific video input.
- Observe console output for "Distress Detected" logs.
- specific visuals (bounding boxes, flow vectors, density heatmaps).
