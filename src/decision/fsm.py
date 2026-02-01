class FSM:
    """
    Module 10: Decision Logic (State Machine)
    Manages the global state of the crowd distress system.
    States: NORMAL, WARNING, DISTRESS.
    """
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    DISTRESS = "DISTRESS"
    
    def __init__(self, warning_thresh=0.08, distress_thresh=0.15, persist_frames=5):
        """
        Args:
            warning_thresh (float): AIS confidence needed for WARNING.
            distress_thresh (float): AIS confidence needed for DISTRESS.
            persist_frames (int): Number of consecutive frames to trigger state change (smoothing).
        """
        self.state = self.NORMAL
        self.history = []
        self.warning_thresh = warning_thresh
        self.distress_thresh = distress_thresh
        self.persist_frames = persist_frames
        
    def update(self, anomaly_detected, confidence):
        """
        Update state based on AIS output.
        """
        # Append current confidence (0 if no anomaly)
        val = confidence if anomaly_detected else 0.0
        self.history.append(val)
        if len(self.history) > self.persist_frames:
            self.history.pop(0)
            
        # Smooth confidence (moving average)
        avg_conf = sum(self.history) / len(self.history)
        
        # State Transitions
        if avg_conf > self.distress_thresh:
            self.state = self.DISTRESS
        elif avg_conf > self.warning_thresh:
            self.state = self.WARNING
        else:
            self.state = self.NORMAL
            
        return self.state, avg_conf

if __name__ == "__main__":
    fsm = FSM()
    print(fsm.update(True, 0.5)) # WARNING?
    print(fsm.update(True, 0.8)) # Accumulating...
    print(fsm.update(True, 0.9))
    print(fsm.update(True, 0.9))
    print(fsm.update(True, 0.9)) # Should be DISTRESS now
    print(fsm.state)
