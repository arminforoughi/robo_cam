"""
Simple Camera Client - Receives and displays raw camera stream
Ultra lightweight - no dependencies except opencv and requests
"""

import cv2
import requests
import numpy as np
import argparse
import time
from threading import Thread
import queue


class SimpleStreamClient:
    """Client for receiving and displaying camera stream"""
    
    def __init__(self, server_url: str = "http://localhost:5000"):
        """
        Initialize stream client
        
        Args:
            server_url: Base URL of the streaming server
        """
        self.server_url = server_url.rstrip('/')
        self.running = False
    
    def display_stream(self):
        """Display stream in OpenCV window"""
        video_url = f"{self.server_url}/video_feed"
        stats_url = f"{self.server_url}/stats"
        
        self.running = True
        frame_count = 0
        start_time = time.time()
        client_fps = 0.0
        
        # Frame buffer (thread-safe)
        frame_queue = queue.Queue(maxsize=2)
        
        def stream_reader(url, frame_queue):
            """Thread function to read MJPEG stream"""
            while self.running:
                try:
                    response = requests.get(url, stream=True, timeout=5)
                    if response.status_code != 200:
                        time.sleep(1)
                        continue
                    
                    bytes_data = bytes()
                    for chunk in response.iter_content(chunk_size=1024):
                        if not self.running:
                            break
                        bytes_data += chunk
                        a = bytes_data.find(b'\xff\xd8')  # JPEG start
                        b = bytes_data.find(b'\xff\xd9')  # JPEG end
                        
                        if a != -1 and b != -1:
                            jpg = bytes_data[a:b+2]
                            bytes_data = bytes_data[b+2:]
                            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                            if frame is not None:
                                # Put frame in queue (drop old if full)
                                if frame_queue.full():
                                    try:
                                        frame_queue.get_nowait()
                                    except:
                                        pass
                                frame_queue.put(frame)
                except Exception as e:
                    if self.running:
                        print(f"Stream error: {e}, retrying...")
                    time.sleep(1)
        
        print(f"Connecting to server: {self.server_url}")
        print("Press 'q' to quit, 's' to save frame")
        
        # Start stream reader thread
        stream_thread = Thread(target=stream_reader, args=(video_url, frame_queue), daemon=True)
        stream_thread.start()
        
        # Give stream time to connect
        time.sleep(2)
        
        while self.running:
            try:
                frame = frame_queue.get(timeout=1.0)
            except:
                print("No frames received, retrying...")
                time.sleep(1)
                continue
            
            # Get stats
            try:
                stats_response = requests.get(stats_url, timeout=1)
                if stats_response.status_code == 200:
                    stats = stats_response.json()
                    server_fps = stats.get('fps', 0)
                    resolution = stats.get('resolution', 'Unknown')
                    
                    # Draw stats on frame
                    info_text = [
                        f"Server FPS: {server_fps:.1f}",
                        f"Client FPS: {client_fps:.1f}",
                        f"Resolution: {resolution}"
                    ]
                    
                    y_offset = 30
                    for i, text in enumerate(info_text):
                        cv2.putText(frame, text, (10, y_offset + i * 25),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            except:
                pass
            
            # Calculate client FPS
            frame_count += 1
            elapsed = time.time() - start_time
            if elapsed > 0:
                client_fps = frame_count / elapsed
                if frame_count % 30 == 0:
                    frame_count = 0
                    start_time = time.time()
            
            # Show frame
            cv2.imshow('Camera Stream (Client)', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite(f'camera_frame_{int(time.time())}.jpg', frame)
                print("Frame saved")
        
        self.running = False
        cv2.destroyAllWindows()


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Simple Camera Stream Client')
    parser.add_argument('--server', type=str, default='http://localhost:5000',
                       help='Server URL (e.g., http://192.168.1.100:5000)')
    
    args = parser.parse_args()
    
    client = SimpleStreamClient(server_url=args.server)
    
    try:
        client.display_stream()
    except KeyboardInterrupt:
        print("\nStopping client...")
        client.running = False


if __name__ == "__main__":
    main()

