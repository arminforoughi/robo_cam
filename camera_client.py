"""
Camera Client - Receives and displays stream from server
Lightweight client that doesn't do any computation
"""

import cv2
import requests
import numpy as np
import argparse
import time
from threading import Thread
import json
import queue


class StreamClient:
    """Client for receiving and displaying camera stream"""
    
    def __init__(self, server_url: str = "http://localhost:5000"):
        """
        Initialize stream client
        
        Args:
            server_url: Base URL of the streaming server
        """
        self.server_url = server_url.rstrip('/')
        self.running = False
    
    def get_frame_from_stream(self, stream_url: str):
        """Get a single frame from MJPEG stream"""
        try:
            response = requests.get(stream_url, stream=True, timeout=5)
            if response.status_code != 200:
                return None
            
            bytes_data = bytes()
            for chunk in response.iter_content(chunk_size=1024):
                bytes_data += chunk
                a = bytes_data.find(b'\xff\xd8')  # JPEG start
                b = bytes_data.find(b'\xff\xd9')  # JPEG end
                
                if a != -1 and b != -1:
                    jpg = bytes_data[a:b+2]
                    bytes_data = bytes_data[b+2:]
                    frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        return frame
            return None
        except requests.exceptions.RequestException as e:
            print(f"Connection error: {e}")
            return None
        except Exception as e:
            print(f"Error receiving frame: {e}")
            return None
    
    def display_stream(self, stream_type: str = 'both'):
        """
        Display stream in OpenCV window
        
        Args:
            stream_type: 'detection', 'depth', or 'both'
        """
        detection_url = f"{self.server_url}/video_feed"
        depth_url = f"{self.server_url}/depth_feed"
        stats_url = f"{self.server_url}/stats"
        
        self.running = True
        frame_count = 0
        start_time = time.time()
        client_fps = 0.0
        
        # Frame buffers (thread-safe)
        detection_queue = queue.Queue(maxsize=2)
        depth_queue = queue.Queue(maxsize=2)
        
        def stream_reader(url, frame_queue, name):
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
                        print(f"{name} stream error: {e}, retrying...")
                    time.sleep(1)
        
        print(f"Connecting to server: {self.server_url}")
        print("Press 'q' to quit, 's' to save frame")
        
        # Start stream reader threads
        threads = []
        if stream_type in ['detection', 'both']:
            t = Thread(target=stream_reader, args=(detection_url, detection_queue, "Detection"), daemon=True)
            t.start()
            threads.append(t)
        
        if stream_type in ['depth', 'both']:
            t = Thread(target=stream_reader, args=(depth_url, depth_queue, "Depth"), daemon=True)
            t.start()
            threads.append(t)
        
        # Give streams time to connect
        time.sleep(2)
        
        while self.running:
            frames = {}
            
            # Get detection frame
            if stream_type in ['detection', 'both']:
                try:
                    frame = detection_queue.get(timeout=0.5)
                    frames['detection'] = frame
                except:
                    pass
            
            # Get depth frame
            if stream_type in ['depth', 'both']:
                try:
                    frame = depth_queue.get(timeout=0.5)
                    frames['depth'] = frame
                except:
                    pass
            
            if not frames:
                continue
            
            # Display frames
            if stream_type == 'both' and 'detection' in frames and 'depth' in frames:
                # Side by side
                display = np.hstack([frames['detection'], frames['depth']])
            elif 'detection' in frames:
                display = frames['detection']
            elif 'depth' in frames:
                display = frames['depth']
            else:
                continue
            
            # Get stats
            try:
                stats_response = requests.get(stats_url, timeout=1)
                if stats_response.status_code == 200:
                    stats = stats_response.json()
                    server_fps = stats.get('fps', 0)
                    detections = stats.get('detections', 0)
                    
                    # Draw stats on frame
                    info_text = [
                        f"Server FPS: {server_fps:.1f}",
                        f"Client FPS: {client_fps:.1f}",
                        f"Detections: {detections}"
                    ]
                    
                    y_offset = 30
                    for i, text in enumerate(info_text):
                        cv2.putText(display, text, (10, y_offset + i * 25),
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
            cv2.imshow('Robot Perception Stream (Client)', display)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite(f'client_frame_{int(time.time())}.jpg', display)
                print("Frame saved")
        
        self.running = False
        cv2.destroyAllWindows()
    
    def get_detections(self):
        """Get current detections as JSON"""
        try:
            response = requests.get(f"{self.server_url}/detections", timeout=2)
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            print(f"Error getting detections: {e}")
        return None


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Robot Perception Stream Client')
    parser.add_argument('--server', type=str, default='http://localhost:5000',
                       help='Server URL (e.g., http://192.168.1.100:5000)')
    parser.add_argument('--stream', type=str, default='both',
                       choices=['detection', 'depth', 'both'],
                       help='Stream type to display')
    
    args = parser.parse_args()
    
    client = StreamClient(server_url=args.server)
    
    try:
        client.display_stream(stream_type=args.stream)
    except KeyboardInterrupt:
        print("\nStopping client...")
        client.running = False

if __name__ == "__main__":
    main()

