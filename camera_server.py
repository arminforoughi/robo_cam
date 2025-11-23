"""
Camera Server - Runs heavy computation and streams results
Streams object detection + depth estimation over HTTP
"""

import cv2
import numpy as np
from camera_detection import RobotPerception
from flask import Flask, Response, jsonify
import threading
import time
import argparse


class StreamingServer:
    """HTTP server for streaming camera feed with object detection and depth"""
    
    def __init__(self, 
                 camera_id: int = 0,
                 depth_model: str = "MiDaS_small",
                 detection_model: str = "n",
                 port: int = 5000,
                 width: int = 640,
                 height: int = 480):
        """
        Initialize streaming server
        
        Args:
            camera_id: Camera device ID
            depth_model: Depth estimation model
            detection_model: YOLO model size
            port: HTTP server port
            width: Frame width
            height: Frame height
        """
        self.port = port
        self.width = width
        self.height = height
        
        # Initialize perception system
        self.perception = RobotPerception(
            depth_model=depth_model,
            detection_model=detection_model,
            camera_id=camera_id
        )
        
        if not self.perception.initialize_camera(width, height):
            raise RuntimeError(f"Failed to initialize camera {camera_id}")
        
        # Frame buffer
        self.frame_lock = threading.Lock()
        self.current_frame = None
        self.current_depth = None
        self.current_detections = []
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
                <title>Robot Perception Stream</title>
                <style>
                    body { 
                        font-family: Arial, sans-serif; 
                        background: #1a1a1a; 
                        color: white;
                        margin: 0;
                        padding: 20px;
                    }
                    .container {
                        max-width: 1400px;
                        margin: 0 auto;
                    }
                    h1 { text-align: center; }
                    .stream-container {
                        display: flex;
                        gap: 20px;
                        justify-content: center;
                        flex-wrap: wrap;
                    }
                    .stream-box {
                        background: #2a2a2a;
                        padding: 10px;
                        border-radius: 8px;
                        text-align: center;
                    }
                    .stream-box h3 {
                        margin-top: 0;
                        color: #4CAF50;
                    }
                    img {
                        border: 2px solid #4CAF50;
                        border-radius: 4px;
                        max-width: 100%;
                    }
                    .info {
                        background: #2a2a2a;
                        padding: 15px;
                        border-radius: 8px;
                        margin-top: 20px;
                    }
                    .info-item {
                        margin: 5px 0;
                    }
                </style>
            </head>
            <body>
                <div class="container">
                    <h1>🤖 Robot Perception Stream</h1>
                    <div class="stream-container">
                        <div class="stream-box">
                            <h3>Detection View</h3>
                            <img src="/video_feed" alt="Detection Stream">
                        </div>
                        <div class="stream-box">
                            <h3>Depth Map</h3>
                            <img src="/depth_feed" alt="Depth Stream">
                        </div>
                    </div>
                    <div class="info">
                        <h3>Stream Info</h3>
                        <div class="info-item">FPS: <span id="fps">0</span></div>
                        <div class="info-item">Detections: <span id="detections">0</span></div>
                        <div class="info-item">Status: <span id="status">Connected</span></div>
                    </div>
                </div>
                <script>
                    // Update stats
                    setInterval(async () => {
                        try {
                            const res = await fetch('/stats');
                            const data = await res.json();
                            document.getElementById('fps').textContent = data.fps.toFixed(1);
                            document.getElementById('detections').textContent = data.detections;
                        } catch (e) {
                            document.getElementById('status').textContent = 'Disconnected';
                        }
                    }, 1000);
                </script>
            </body>
            </html>
            """
        
        @self.app.route('/video_feed')
        def video_feed():
            """MJPEG stream of detection view"""
            return Response(
                self.generate_frames('detection'),
                mimetype='multipart/x-mixed-replace; boundary=frame'
            )
        
        @self.app.route('/depth_feed')
        def depth_feed():
            """MJPEG stream of depth map"""
            return Response(
                self.generate_frames('depth'),
                mimetype='multipart/x-mixed-replace; boundary=frame'
            )
        
        @self.app.route('/stats')
        def stats():
            """Get current statistics"""
            with self.frame_lock:
                return jsonify({
                    'fps': self.fps,
                    'detections': len(self.current_detections),
                    'frame_count': self.frame_count
                })
        
        @self.app.route('/detections')
        def detections():
            """Get current detections as JSON"""
            with self.frame_lock:
                return jsonify({
                    'detections': self.current_detections,
                    'timestamp': time.time()
                })
    
    def generate_frames(self, stream_type: str):
        """Generate frames for MJPEG streaming"""
        while self.running:
            with self.frame_lock:
                if stream_type == 'detection' and self.current_frame is not None:
                    frame = self.current_frame.copy()
                elif stream_type == 'depth' and self.current_depth is not None:
                    frame = self.current_depth.copy()
                else:
                    # Black frame if no data
                    frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            
            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ret:
                continue
            
            frame_bytes = buffer.tobytes()
            
            # Yield frame in MJPEG format
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            time.sleep(0.033)  # ~30 FPS
    
    def process_frames(self):
        """Process frames in background thread"""
        while self.running:
            ret, frame = self.perception.cap.read()
            if not ret:
                print("Failed to read frame")
                time.sleep(0.1)
                continue
            
            # Process frame
            annotated, depth_map, detections = self.perception.process_frame(frame)
            
            # Colorize depth map
            depth_colored = cv2.applyColorMap(depth_map, cv2.COLORMAP_JET)
            
            # Update frame buffer
            with self.frame_lock:
                self.current_frame = annotated
                self.current_depth = depth_colored
                self.current_detections = [
                    {
                        'class_name': d['class_name'],
                        'confidence': float(d['confidence']),
                        'bbox': d['bbox'],
                        'depth': float(d['relative_depth'])
                    }
                    for d in detections
                ]
                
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
        
        # Start processing thread
        self.processing_thread = threading.Thread(target=self.process_frames, daemon=True)
        self.processing_thread.start()
        
        print(f"\n{'='*60}")
        print("🤖 Robot Perception Streaming Server")
        print(f"{'='*60}")
        print(f"📹 Camera: {self.perception.camera_id}")
        print(f"🌐 Server running on:")
        print(f"   Local:   http://localhost:{self.port}")
        print(f"   Network: http://0.0.0.0:{self.port}")
        print(f"\n📺 Stream URLs:")
        print(f"   Detection: http://localhost:{self.port}/video_feed")
        print(f"   Depth:     http://localhost:{self.port}/depth_feed")
        print(f"   Stats:     http://localhost:{self.port}/stats")
        print(f"   Web UI:    http://localhost:{self.port}/")
        print(f"\nPress Ctrl+C to stop")
        print(f"{'='*60}\n")
        
        # Run Flask app
        self.app.run(host='0.0.0.0', port=self.port, threaded=True, debug=False)
    
    def stop(self):
        """Stop the server"""
        self.running = False
        if self.processing_thread:
            self.processing_thread.join(timeout=2.0)
        self.perception.cleanup()


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Robot Perception Streaming Server')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID')
    parser.add_argument('--port', type=int, default=5000, help='Server port')
    parser.add_argument('--depth-model', type=str, default='MiDaS_small',
                       choices=['MiDaS_small', 'DPT_Large', 'DPT_Hybrid'],
                       help='Depth estimation model')
    parser.add_argument('--detection-model', type=str, default='n',
                       choices=['n', 's', 'm', 'l', 'x'],
                       help='YOLO model size')
    parser.add_argument('--width', type=int, default=640, help='Frame width')
    parser.add_argument('--height', type=int, default=480, help='Frame height')
    
    args = parser.parse_args()
    
    server = StreamingServer(
        camera_id=args.camera,
        depth_model=args.depth_model,
        detection_model=args.detection_model,
        port=args.port,
        width=args.width,
        height=args.height
    )
    
    try:
        server.start()
    except KeyboardInterrupt:
        print("\n\nStopping server...")
        server.stop()
        print("Server stopped.")


if __name__ == "__main__":
    main()


