import random
import numpy as np
from deap import base, creator, tools, algorithms

class EvolutionaryOptimizer:
    """
    Module 9: Evolutionary Optimization
    Uses Genetic Algorithm (via DEAP) to optimize AIS parameters (e.g. Negative Selection threshold).
    """
    def __init__(self):
        # Setup DEAP
        # Minimize False Positives (Fitness is single objective)
        if not hasattr(creator, "FitnessMin"):
            creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMin)
            
        self.toolbox = base.Toolbox()
        
        # Individual: [threshold (0.01-0.5), w_density, w_div, w_beh, w_aud]
        # But let's keep it simple: just optimize 'threshold' for the AIS detector radius.
        self.toolbox.register("attr_float", random.uniform, 0.05, 0.4)
        self.toolbox.register("individual", tools.initRepeat, creator.Individual, self.toolbox.attr_float, n=1)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        
        # Register operators
        self.toolbox.register("mate", tools.cxBlend, alpha=0.5)
        self.toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.05, indpb=0.2)
        self.toolbox.register("select", tools.selTournament, tournsize=3)
        
    def evaluate(self, individual, validation_data, ais_instance):
        """
        Evaluate an individual (parameter set).
        Goal: Minimize False Positives on validation data (which is assumed Normal).
        """
        threshold = individual[0]
        # Update AIS threshold
        ais_instance.threshold = threshold
        # We need to regenerate detectors with this new threshold (expensive!)
        # Or if detectors are fixed, threshold affects matching.
        # Negative selection: Generate detectors such that they don't cover Self.
        # If threshold changes, we need to regenerate detectors or at least re-validate them.
        
        # Taking a shortcut for runtime efficiency in this demo:
        # Assuming detectors are already generated reasonably, changing threshold affects OVERLAP with Self.
        # If threshold is too large, we might flag 'Self' as anomaly (False Positive).
        # We want threshold as large as possible (to catch anomalies) WITHOUT flagging Self?
        # Actually NSA: Detectors cover Non-Self. 
        # If we have validation 'Self' data, we want 0 detections.
        # Objective here: Minimize Matches on Self Data.
        
        fps = 0
        for vec in validation_data:
            is_anom, _ = ais_instance.detect(vec)
            if is_anom:
                fps += 1
                
        # Also penalize very small thresholds (useless detectors)
        # Add regularization: -10 * threshold (we want larger threshold) -> Minimize (fps - 10*threshold)
        # So high threshold is good (negative score), high FPS is bad (positive score).
        
        return (fps - 10.0 * threshold,)
        
    def optimize(self, validation_data, ais_instance, generations=5):
        """
        Run the GA.
        """
        self.toolbox.register("evaluate", self.evaluate, validation_data=validation_data, ais_instance=ais_instance)
        
        pop = self.toolbox.population(n=10)
        hof = tools.HallOfFame(1)
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("min", np.min)
        
        # Run
        algorithms.eaSimple(pop, self.toolbox, cxpb=0.5, mutpb=0.2, ngen=generations, stats=stats, halloffame=hof, verbose=True)
        
        best_threshold = hof[0][0]
        print(f"Optimization complete. Best Threshold: {best_threshold}")
        return best_threshold

if __name__ == "__main__":
    # Test stub
    from immune_system import AISCore
    
    evo = EvolutionaryOptimizer()
    ais = AISCore(dimension=2)
    # Fake generated detectors
    ais.detectors = [np.array([0.8, 0.8])] 
    
    # Fake validation data (Self) - should be around 0.2, 0.2
    val_data = np.random.normal(0.2, 0.05, (10, 2))
    
    evo.optimize(val_data, ais)
