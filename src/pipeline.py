from src.vision.ingestion import VideoIngestion
from src.vision.detection import PoseDetector
from src.vision.density import CrowdDensityEstimator
from src.vision.flow import CrowdFlowAnalyzer
from src.vision.behavior import BehaviorAnalyzer
from src.audio.simulation import AudioSimulator
from src.ais.feature_fusion import FeatureFusion
from src.ais.immune_system import AISCore
from src.decision.fsm import FSM
from src.decision.visualizer import Visualizer
import numpy as np
import time

class CrowdDistressSystem:
    def __init__(self, video_source=0):
        # Initialize Modules
        self.ingestion = VideoIngestion(source=video_source)
        self.detector = PoseDetector()
        self.density_est = CrowdDensityEstimator()
        self.flow_analyzer = CrowdFlowAnalyzer()
        self.behavior_analyzer = BehaviorAnalyzer()
        self.audio_sim = AudioSimulator()
        self.fusion = FeatureFusion()
        self.ais = AISCore()
        
        # Pre-train AIS (Mock)
        print("Initializing AIS (Generating detectors based on assumption of normality)...")
        # In real scenario, we'd feed normal data first. 
        # Here we generate detectors that cover the 'anomalous' space (high density, high chaos)
        # 1. Generate random detectors that are NOT self
        self_samples = [np.array([0.2, 0.2, 0.4, 0.1, 0.1, 0.1])] # Mock self
        self.ais.generate_detectors(self_samples, timeout=100)
        
        # 2. HEURISTIC: Manually inject "Universal Distress Detectors"
        # Since random generation might miss the specific "stampede" corner of the vector space,
        # we add detectors specifically centered on High Density / High Divergence.
        # Vector: [Density, Peak, Div_Mean, Div_Var, Beh_Var, Audio]
        distress_profile = np.array([0.8, 0.8, 0.8, 0.8, 0.5, 0.5]) 
        self.ais.detectors.append(distress_profile)
        # Add a few more around it
        self.ais.detectors.append(np.array([0.9, 0.9, 0.9, 0.9, 0.8, 0.8]))
        self.ais.detectors.append(np.array([0.6, 0.6, 0.7, 0.5, 0.3, 0.3]))
        
        # 3. CRUSH DETECTOR: High Density, but Neutral/Low Flow (Static Crush)
        # [High Density, High Peak, Neutral Div (0.5), Low Var, Low Var, Low Audio]
        self.ais.detectors.append(np.array([0.9, 0.9, 0.5, 0.1, 0.1, 0.1]))
        
        # Increase radius/threshold to make matching easier
        self.ais.threshold = 0.3 # Increased from 0.25
        
        self.fsm = FSM()
        self.visualizer = Visualizer()
        
    def run(self):
        print("Starting Pipeline...")
        frame_idx = 0
        
        try:
            for frame, norm_frame in self.ingestion.stream():
                start_t = time.time()
                frame_idx += 1
                
                # 1. Vision: Pose
                skeletons, results = self.detector.detect(frame)
                
                # 2. Vision: Density
                grid, density_map = self.density_est.check_density(skeletons)
                edge_rho = self.density_est.get_edge_density(frame)
                
                # 3. Vision: Flow
                flow, div_map = self.flow_analyzer.compute_flow(frame)
                
                # 4. Vision: Behavior
                # Track people
                self.behavior_analyzer.update_tracks(skeletons, frame_idx)
                beh_var = self.behavior_analyzer.calculate_stability()
                
                # 5. Audio
                audio_feats = self.audio_sim.get_features()
                
                # 6. Fusion
                # Hack: Inject edge density into the vector if skeleton density is low
                # If d_mean (feat_vec[0]) is near 0 but edge_rho is high -> Override
                
                feat_vec = self.fusion.construct_vector(
                    density_map, div_map, beh_var, audio_feats
                )
                
                # Fallback Logic:
                # If Density (vec[0]) is < 0.1 but Edge Density > 0.05, boost Density
                if feat_vec[0] < 0.1 and edge_rho > 0.05:
                    # Map edge_rho (0.05 - 0.2 typically) to Density (0.5 - 1.0)
                    # aggressive boost: if edge > 0.08, we want density -> 1.0
                    boost = min((edge_rho - 0.05) * 30.0, 1.0)
                    feat_vec[0] = max(feat_vec[0], boost)
                    feat_vec[1] = max(feat_vec[1], boost) # Peak also
                    
                # 7. AIS Detection
                is_anomaly, conf = self.ais.detect(feat_vec)
                
                # 8. Decision
                state, avg_conf = self.fsm.update(is_anomaly, conf)
                
                # 9. Visualize
                out_frame = self.visualizer.draw(
                    frame, state, avg_conf, results, flow, density_map
                )
                
                proc_time = (time.time() - start_t) * 1000
                if frame_idx % 30 == 0:
                     print(f"Frame {frame_idx} | State: {state} | Conf: {avg_conf:.2f}")
                # print(f"Frame {frame_idx}: {state} (Conf: {avg_conf:.2f}), Time: {proc_time:.1f}ms")
                
                yield out_frame, state
                
        finally:
            self.ingestion.release()

if __name__ == "__main__":
    system = CrowdDistressSystem(0)
    for frame, state in system.run():
        break
