import numpy as np

class AISCore:
    """
    Module 8: Artificial Immune System Core
    Implements Negative Selection Algorithm (NSA) for Anomaly Detection.
    """
    def __init__(self, dimension=6, max_detectors=100, threshold=0.1):
        """
        Args:
            dimension (int): Size of feature vector.
            max_detectors (int): Number of detectors to generate.
            threshold (float): Matching radius (r).
        """
        self.dimension = dimension
        self.max_detectors = max_detectors
        self.threshold = threshold
        self.detectors = [] # List of center points
        
    def generate_detectors(self, self_samples, timeout=1000):
        """
        Generate detectors using Negative Selection.
        
        Args:
            self_samples (list/np.ndarray): Collection of 'normal' vectors.
            timeout (int): Max attempts to generate a valid detector.
        """
        self.detectors = []
        self_samples = np.array(self_samples)
        
        attempts = 0
        while len(self.detectors) < self.max_detectors and attempts < timeout * self.max_detectors:
            attempts += 1
            # 1. Randomly generate a candidate detector
            candidate = np.random.rand(self.dimension)
            
            # 2. Check overlap with Self (Negative Selection)
            # If dist(candidate, any_self) < threshold, it matches self -> discard
            if len(self_samples) > 0:
                dists = np.linalg.norm(self_samples - candidate, axis=1)
                if np.any(dists < self.threshold):
                    continue # Discard: matches self
            
            # 3. Add to detector set
            self.detectors.append(candidate)
            
        print(f"Generated {len(self.detectors)} detectors after {attempts} attempts.")
        
    def detect(self, feature_vector):
        """
        Check if feature vector is anomalous (matches any detector).
        
        Args:
            feature_vector (np.ndarray): Input to test.
            
        Returns:
            is_anomaly (bool): True if anomaly detected.
            confidence (float): Distance to nearest detector (proxy for severity) or num matches.
        """
        if not self.detectors:
            return False, 0.0
            
        # Check against all detectors
        detectors = np.array(self.detectors)
        dists = np.linalg.norm(detectors - feature_vector, axis=1)
        
        # Matches = distance < threshold
        matches = dists < self.threshold
        num_matches = np.sum(matches)
        
        if num_matches > 0:
            # Return confidence based on proximity to the nearest matching detector
            # Conf = 1.0 - (min_dist / threshold)
            # If we are effectively at the center of a detector, conf -> 1.0
            min_dist = np.min(dists[matches])
            confidence = 1.0 - (min_dist / self.threshold)
            return True, max(0.0, min(confidence, 1.0))
        
        return False, 0.0

if __name__ == "__main__":
    ais = AISCore(dimension=2)
    # Train heavily on 0.5, 0.5 region
    self_data = np.random.normal(0.5, 0.05, (100, 2))
    ais.generate_detectors(self_data)
    
    # Test normal
    is_anom, conf = ais.detect(np.array([0.5, 0.5]))
    print(f"Normal sample (0.5,0.5) anomaly? {is_anom} (conf: {conf})")
    
    # Test abnormal
    is_anom, conf = ais.detect(np.array([0.9, 0.9]))
    print(f"Anomalous sample (0.9,0.9) anomaly? {is_anom} (conf: {conf})")
