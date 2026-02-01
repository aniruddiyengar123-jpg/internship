import cv2
import numpy as np
import os

class VideoIngestion:
    """
    Module 1: Offline Crowd Data Ingestion
    Handles loading of video files, camera streams, or YouTube URLs and frame extraction/normalization.
    """
    def __init__(self, source=0, resize_dim=(640, 480)):
        """
        Initialize the video ingestion module.
        
        Args:
            source (str or int): Path to video file, camera index (default 0), or YouTube URL.
            resize_dim (tuple): Target (width, height) to resize frames.
        """
        self.source = source
        self.resize_dim = resize_dim
        
        # Check if source is a YouTube URL
        if isinstance(self.source, str) and ("youtube.com" in self.source or "youtu.be" in self.source):
            try:
                import yt_dlp
                print(f"Resolving YouTube URL: {self.source}...")
                ydl_opts = {'format': 'best', 'quiet': True}
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(self.source, download=False)
                    self.source = info['url']
                    print("Stream URL resolved.")
            except ImportError:
                print("Error: yt-dlp not installed. Please install it to use YouTube URLs.")
                raise
            except Exception as e:
                print(f"Error resolving YouTube URL: {e}")
                raise

        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            # Try converting to int if string represents a number (e.g. '0')
            try:
                self.source = int(self.source)
                self.cap = cv2.VideoCapture(self.source)
            except:
                pass
            
            if not self.cap.isOpened():
                raise ValueError(f"Could not open video source: {self.source}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
    def stream(self):
        """
        Generator that yields pre-processed frames.
        
        Yields:
            tuple: (frame, normalized_frame)
                frame (np.ndarray): Original uint8 frame (resized).
                normalized_frame (np.ndarray): Float32 swirled 0-1.
        """
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Resize
            if self.resize_dim is not None:
                frame = cv2.resize(frame, self.resize_dim)
            
            # Normalize (0-1 float range) for analysis
            normalized_frame = frame.astype(np.float32) / 255.0
            
            yield frame, normalized_frame

    def get_info(self):
        return {
            "source": str(self.source)[:50] + "...", # Truncate long URLs
            "fps": self.fps,
            "total_frames": self.frame_count,
            "resolution": self.resize_dim
        }

    def release(self):
        self.cap.release()

if __name__ == "__main__":
    # Test stub
    try:
        print("Testing VideoIngestion...")
        # Use a dummy calculation if camera not available
        ingest = VideoIngestion(0) 
        print(ingest.get_info())
        for f, nf in ingest.stream():
            print(f"Frame shape: {f.shape}, Norm shape: {nf.shape}")
            break
        ingest.release()
    except Exception as e:
        print(f"Ingestion test error: {e}")
