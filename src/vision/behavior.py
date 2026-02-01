import numpy as np
import collections

class BehaviorAnalyzer:
    """
    Module 5: Pose Stability & Behavioral Cues
    Tracks skeletons over time and calculates stability/variance metrics.
    """
    def __init__(self, history_len=30, max_dist=50):
        """
        Args:
            history_len (int): Number of frames to keep for variance calc.
            max_dist (float): Max pixels to match a track between frames.
        """
        self.history_len = history_len
        self.max_dist = max_dist
        
        # Dictionary of tracks: {id: deque([keypoints_frame_i, ...])}
        self.tracks = {}
        # Metadata: {id: last_seen_frame_idx}
        self.track_meta = {}
        self.next_id = 0
        
    def update_tracks(self, skeletons, frame_idx):
        """
        Update tracks with new skeletons using simple greedy assignment.
        
        Args:
            skeletons (list): List of (17, 3) arrays.
            frame_idx (int): Current frame index.
            
        Returns:
            active_ids (list): List of IDs updated in this frame.
        """
        # Convert to centroids for matching
        centroids = []
        for skel in skeletons:
            valid = skel[:, 2] > 0.3
            if np.sum(valid) > 0:
                centroids.append(np.mean(skel[valid, :2], axis=0))
            else:
                centroids.append(np.array([0, 0])) # Should filter these out preferably
                
        active_ids = []
        
        # Simple matching
        # Existing tracks
        existing_ids = list(self.tracks.keys())
        
        if not existing_ids:
            # Assign all new
            for i, skel in enumerate(skeletons):
                self.tracks[self.next_id] = collections.deque([skel], maxlen=self.history_len)
                self.track_meta[self.next_id] = frame_idx
                active_ids.append(self.next_id)
                self.next_id += 1
            return active_ids
            
        # Match current centroids to existing track last positions
        # This is a very basic O(N^2) matcher, acceptable for small N
        used_tracks = set()
        
        for i, center in enumerate(centroids):
            best_id = -1
            min_d = float('inf')
            
            for tid in existing_ids:
                if tid in used_tracks:
                    continue
                
                # Get last known center of this track
                last_skel = self.tracks[tid][-1]
                valid = last_skel[:, 2] > 0.3
                if np.sum(valid) > 0:
                    last_center = np.mean(last_skel[valid, :2], axis=0)
                else:
                    last_center = np.array([0., 0.])
                    
                dist = np.linalg.norm(center - last_center)
                if dist < self.max_dist and dist < min_d:
                    min_d = dist
                    best_id = tid
            
            if best_id != -1:
                # Match found
                self.tracks[best_id].append(skeletons[i])
                self.track_meta[best_id] = frame_idx
                used_tracks.add(best_id)
                active_ids.append(best_id)
            else:
                # New track
                self.tracks[self.next_id] = collections.deque([skeletons[i]], maxlen=self.history_len)
                self.track_meta[self.next_id] = frame_idx
                active_ids.append(self.next_id)
                self.next_id += 1
                
        # Prune old tracks
        to_remove = []
        for tid, last_frame in self.track_meta.items():
            if frame_idx - last_frame > 10: # Lost for 10 frames
                to_remove.append(tid)
        for tid in to_remove:
            del self.tracks[tid]
            del self.track_meta[tid]
            
        return active_ids

    def calculate_stability(self):
        """
        Calculate stability metric for all active tracks.
        Lower stability = higher variance = possible distress.
        
        Returns:
            avg_variance (float): Average keypoint variance across all people.
        """
        variances = []
        for tid, history in self.tracks.items():
            if len(history) < 5:
                continue
            
            # Convert deque to array (T, 17, 3)
            hist_arr = np.array(history)
            
            # Select specific joints relevant for panic (e.g., arms: 5,6,7,8,9,10)
            # COCO: 5=L_shoulder, 6=R_shoulder, 7=L_elbow, 8=R_elbow, 9=L_wrist, 10=R_wrist
            # Just take variance of all x,y coordinates
            # Variance of position (movement speed changes/jitters)
            
            # Only consider valid points (conf > 0.3)
            # This is tricky with changing visibility. 
            # Simple approach: Variance of the Centroid velocity
            
            # 1. Calculate centroids for each frame in history
            centroids = []
            for skel in hist_arr:
                 valid = skel[:, 2] > 0.3
                 if np.sum(valid) > 0:
                     centroids.append(np.mean(skel[valid, :2], axis=0))
            
            if len(centroids) < 5:
                continue
                
            centroids = np.array(centroids)
            # Velocity
            vel = np.diff(centroids, axis=0)
            # Acceleration / Variance of velocity
            # panic = erratic movement = high variance in velocity direction/magnitude
            
            var_vel = np.var(vel)
            variances.append(var_vel)
            
        if not variances:
            return 0.0
            
        return np.mean(variances)

if __name__ == "__main__":
    analyzer = BehaviorAnalyzer()
    # Test stub
    # Simulate a person moving smoothly then erratically
    pass
