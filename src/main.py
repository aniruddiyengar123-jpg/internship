import cv2
import argparse
from src.pipeline import CrowdDistressSystem

def main():
    parser = argparse.ArgumentParser(description="Privacy-Preserving Crowd Distress Detection System")
    parser.add_argument("--source", type=str, default="0", help="Video source (0 for webcam, or path to file)")
    parser.add_argument("--display", action="store_true", help="Display video output")
    
    args = parser.parse_args()
    
    source = args.source
    # Check if digit
    if source.isdigit():
        source = int(source)
        
    system = CrowdDistressSystem(source)
    
    print(f"System initialized. Processing source: {source}")
    print("Press 'q' to quit.")
    
    try:
        for idx, (frame, state) in enumerate(system.run()):
            if args.display:
                cv2.imshow("Crowd Distress AI", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                if idx % 30 == 0:
                     print(f"Processing Frame {idx}... State: {state}")
    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"\nError: {e}")
    finally:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
