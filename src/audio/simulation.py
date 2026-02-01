import numpy as np

class AudioSimulator:
    """
    Module 6: Audio Feature Simulation
    Simulates audio features (e.g. decibel level, spectral flux) since hardware is absent.
    """
    def __init__(self):
        pass
    
    def get_features(self):
        """
        Generate random simulated audio features.
        In a real system, this would read from a mic and perform STFT/MFCC.
        
        Returns:
            features (dict): {'rms_energy': float, 'spectral_flux': float}
        """
        # Simulate base level noise
        rms = np.random.normal(0.2, 0.05)
        flux = np.random.normal(0.1, 0.02)
        
        # Occasionally spike for testing anomaly detection (1% chance)
        if np.random.rand() < 0.01:
            rms += 0.5 # Scream/Shout
            flux += 0.4
            
        return {
            'rms_energy': np.clip(rms, 0, 1),
            'spectral_flux': np.clip(flux, 0, 1)
        }

if __name__ == "__main__":
    sim = AudioSimulator()
    print(sim.get_features())
