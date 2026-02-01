import numpy as np

class FeatureFusion:
    """
    Module 7: Feature Vector Construction
    Normalizes and fuses vision and audio features into a single vector for AIS.
    """
    def __init__(self, weights=None):
        # Weights for fusion if we were doing a weighted sum, 
        # but for AIS vector input, we might just concatenation.
        # If we need a single 'Distress Score' for heuristic baseline:
        self.weights = weights if weights else {
            'density': 0.3,
            'divergence': 0.3,
            'behavior': 0.2,
            'audio': 0.2
        }
    
    def normalize(self, value, min_v, max_v):
        return (value - min_v) / (max_v - min_v + 1e-6)
        
    def construct_vector(self, density_map, flow_div, behavior_var, audio_feats):
        """
        Construct a feature vector.
        
        Args:
            density_map (np.ndarray): Density heatmap.
            flow_div (np.ndarray): Divergence field.
            behavior_var (float): Behavior variance metric.
            audio_feats (dict): Audio features.
            
        Returns:
            vector (np.ndarray): normalized features [d_mean, d_max, div_mean, div_var, beh_var, aud_rms]
        """
        # Extract scalar statistics from maps
        d_mean = np.mean(density_map)
        d_max = np.max(density_map)
        
        div_mean = np.mean(flow_div)
        div_var = np.var(flow_div)
        
        beh_var = behavior_var
        aud_rms = audio_feats.get('rms_energy', 0)
        
        # Heuristic Normalization (Assumed ranges based on typical values)
        # Density: 0 to ~5 (people per cell) -> map 0-1
        # Divergence: -1 to 1 -> map 0-1
        # Variance: 0 to 100 -> map 0-1
        
        vec = np.array([
            d_mean / 5.0,     # Global density
            d_max / 10.0,     # Peak density (congestion point)
            div_mean + 0.5,   # Shift divergence roughly to 0-1
            div_var,          # Divergence variance (chaos)
            beh_var / 100.0,  # Behavior instability
            aud_rms           # Audio level
        ])
        
        return np.clip(vec, 0, 1)

if __name__ == "__main__":
    fusion = FeatureFusion()
    v = fusion.construct_vector(np.zeros((10,10)), np.zeros((10,10)), 10.0, {'rms_energy':0.5})
    print("Feature Vector:", v)
