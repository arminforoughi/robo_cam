"""
Simple Camera Server - Streams raw camera feed without any models
Lightweight and fast - just camera streaming
"""

import cv2
import numpy as np
from flask import Flask, Response
import threading
import time
import argparse


class SimpleCameraServer:
    """HTTP server for streaming raw camera feed"""
    
    def __init__(self, 
                 camera_id: int = 0,
                 port: int = 5000,
                 width: int = 640,
                 height: int = 480,
                 fps: int = 30):
        """
        Initialize simple camera server
        
        Args:
            camera_id: Camera device ID
            port: HTTP server port
            width: Frame width
            height: Frame height
            fps: Target FPS
        """
        self.port = port
        self.width = width
        self.height = height
        self.target_fps = fps
        self.frame_time = 1.0 / fps
        
        # Initialize camera
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to initialize camera {camera_id}")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        
        # Frame buffer
        self.frame_lock = threading.Lock()
        self.current_frame = None
        self.fps = 0.0
        self.frame_count = 0
        self.start_time = time.time()
        
        # Flask app
        self.app = Flask(__name__)
        self.setup_routes()
        
        # Processing thread
        self.running = False
        self.processing_thread = None
    
    def setup_routes(self):
        """Setup Flask routes"""
        
        @self.app.route('/')
        def index():
            """Main page with stream viewer"""
            return """
            <!DOCTYPE html>
            <html>
            <head>
                <title>Camera Stream</title>
                <style>
                    body { 
                        font-family: Arial, sans-serif; 
                        background: #1a1a1a; 
                        color: white;
                        margin: 0;
                        padding: 20px;
                        text-align: center;
                    }
                    .container {
                        max-width: 1200px;
                        margin: 0 auto;
                    }
                    h1 { 
                        color: #4CAF50;
                        margin-bottom: 10px;
                    }
                    .stream-box {
                        background: #2a2a2a;
                        padding: 10px;
                        border-radius: 8px;
                        display: inline-block;
                        margin: 20px auto;
                    }
                    img {
                        border: 2px solid #4CAF50;
                        border-radius: 4px;
                        max-width: 100%;
                        height: auto;
                    }
                    .info {
                        background: #2a2a2a;
                        padding: 15px;
                        border-radius: 8px;
                        margin-top: 20px;
                        display: inline-block;
                    }
                    .info-item {
                        margin: 5px 0;
                        font-size: 14px;
                    }
                    .fps {
                        color: #4CAF50;
                        font-weight: bold;
                    }
                </style>
            </head>
            <body>
                <div class="container">
                    <h1>📹 Camera Stream</h1>
                    <div class="stream-box">
                        <img src="/video_feed" alt="Camera Stream">
                    </div>
                    <div class="info">
                        <div class="info-item">FPS: <span class="fps" id="fps">0</span></div>
                        <div class="info-item">Resolution: <span id="resolution">640x480</span></div>
                        <div class="info-item">Status: <span id="status" style="color: #4CAF50;">Connected</span></div>
                    </div>
                </div>
                <script>
                    // Update stats
                    setInterval(async () => {
                        try {
                            const res = await fetch('/stats');
                            const data = await res.json();
                            document.getElementById('fps').textContent = data.fps.toFixed(1);
                            document.getElementById('resolution').textContent = data.resolution;
                        } catch (e) {
                            document.getElementById('status').textContent = 'Disconnected';
                            document.getElementById('status').style.color = '#f44336';
                        }
                    }, 1000);
                </script>
            </body>
            </html>
            """
        
        @self.app.route('/video_feed')
        def video_feed():
            """MJPEG stream of camera feed"""
            return Response(
                self.generate_frames(),
                mimetype='multipart/x-mixed-replace; boundary=frame'
            )
        
        @self.app.route('/stats')
        def stats():
            """Get current statistics"""
            with self.frame_lock:
                return {
                    'fps': self.fps,
                    'frame_count': self.frame_count,
                    'resolution': f"{self.width}x{self.height}"
                }
    
    def generate_frames(self):
        """Generate frames for MJPEG streaming"""
        while self.running:
            with self.frame_lock:
                if self.current_frame is not None:
                    frame = self.current_frame.copy()
                else:
                    # Black frame if no data
                    frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                    cv2.putText(frame, "No camera feed", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ret:
                continue
            
            frame_bytes = buffer.tobytes()
            
            # Yield frame in MJPEG format
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            time.sleep(self.frame_time)  # Control FPS
    
    def capture_frames(self):
        """Capture frames from camera in background thread"""
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to read frame")
                time.sleep(0.1)
                continue
            
            # Resize if needed
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height))
            
            # Update frame buffer
            with self.frame_lock:
                self.current_frame = frame
                
                # Calculate FPS
                self.frame_count += 1
                elapsed = time.time() - self.start_time
                if elapsed > 0:
                    self.fps = self.frame_count / elapsed
                
                # Reset counter every 100 frames
                if self.frame_count % 100 == 0:
                    self.frame_count = 0
                    self.start_time = time.time()
    
    def start(self):
        """Start the server"""
        self.running = True
        
        # Start capture thread
        self.processing_thread = threading.Thread(target=self.capture_frames, daemon=True)
        self.processing_thread.start()
        
        print(f"\n{'='*60}")
        print("📹 Simple Camera Streaming Server")
        print(f"{'='*60}")
        # Get actual camera properties
        try:
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            print(f"📷 Camera: {actual_width}x{actual_height} @ {actual_fps:.1f} FPS")
        except:
            print(f"📷 Camera: Initialized")
        print(f"📐 Resolution: {self.width}x{self.height}")
        print(f"🎬 Target FPS: {self.target_fps}")
        print(f"\n🌐 Server running on:")
        print(f"   Local:   http://localhost:{self.port}")
        print(f"   Network: http://0.0.0.0:{self.port}")
        print(f"\n📺 Stream URLs:")
        print(f"   Video:   http://localhost:{self.port}/video_feed")
        print(f"   Stats:   http://localhost:{self.port}/stats")
        print(f"   Web UI:  http://localhost:{self.port}/")
        print(f"\nPress Ctrl+C to stop")
        print(f"{'='*60}\n")
        
        # Run Flask app
        try:
            self.app.run(host='0.0.0.0', port=self.port, threaded=True, debug=False)
        except Exception as e:
            print(f"Server error: {e}")
    
    def stop(self):
        """Stop the server"""
        self.running = False
        if self.processing_thread:
            self.processing_thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Simple Camera Streaming Server')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID')
    parser.add_argument('--port', type=int, default=5000, help='Server port')
    parser.add_argument('--width', type=int, default=640, help='Frame width')
    parser.add_argument('--height', type=int, default=480, help='Frame height')
    parser.add_argument('--fps', type=int, default=30, help='Target FPS')
    
    args = parser.parse_args()
    
    server = SimpleCameraServer(
        camera_id=args.camera,
        port=args.port,
        width=args.width,
        height=args.height,
        fps=args.fps
    )
    
    try:
        server.start()
    except KeyboardInterrupt:
        print("\n\nStopping server...")
        server.stop()
        print("Server stopped.")
    except Exception as e:
        print(f"Error: {e}")
        server.stop()


if __name__ == "__main__":
    main()

