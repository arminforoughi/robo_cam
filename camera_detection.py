"""
Hyper Camera Object Detection and Depth Estimation for Robotics
Supports multiple model options for depth estimation and object detection
"""

import cv2
import numpy as np
import torch
from typing import Tuple, Dict, List
import time


class DepthEstimator:
    """Monocular depth estimation using MiDaS or DPT models"""
    
    def __init__(self, model_type: str = "MiDaS_small"):
        """
        Initialize depth estimator
        
        Args:
            model_type: "MiDaS_small" (fastest), "DPT_Large" (most accurate), 
                       "DPT_Hybrid" (balanced)
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_type = model_type
        self.model = None
        self.transform = None
        self._load_model()
    
    def _load_model(self):
        """Load MiDaS depth estimation model"""
        try:
            from transformers import DPTImageProcessor, DPTForDepthEstimation
            
            # Correct HuggingFace model identifiers
            model_name_map = {
                "MiDaS_small": "Intel/dpt-beit-base-384",  # Small, fast model
                "DPT_Large": "Intel/dpt-large-beit-512",    # Large, accurate model
                "DPT_Hybrid": "Intel/dpt-hybrid-midas"      # Hybrid model
            }
            
            model_name = model_name_map.get(self.model_type, "Intel/dpt-beit-base-384")
            
            print(f"Loading depth model: {model_name} on {self.device}")
            self.processor = DPTImageProcessor.from_pretrained(model_name)
            self.model = DPTForDepthEstimation.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            print("Depth model loaded successfully")
        except Exception as e:
            print(f"Error loading depth model: {e}")
            print("Trying alternative MiDaS model...")
            try:
                # Try alternative: MiDaS v3.1 small
                from transformers import AutoImageProcessor, AutoModelForDepthEstimation
                model_name = "Intel/dpt-beit-base-384"
                print(f"Loading alternative model: {model_name}")
                self.processor = AutoImageProcessor.from_pretrained(model_name)
                self.model = AutoModelForDepthEstimation.from_pretrained(model_name)
                self.model.to(self.device)
                self.model.eval()
                print("Alternative depth model loaded successfully")
            except Exception as e2:
                print(f"Alternative model also failed: {e2}")
                print("Falling back to OpenCV-based depth estimation")
                self.model = None
    
    def estimate_depth(self, frame: np.ndarray) -> np.ndarray:
        """
        Estimate depth map from RGB frame
        
        Args:
            frame: BGR image from camera
            
        Returns:
            Normalized depth map (0-255, closer = brighter)
        """
        if self.model is None:
            # Fallback: improved depth approximation using multiple cues
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Method 1: Edge-based depth (edges are often closer)
            edges = cv2.Canny(gray, 50, 150)
            edge_depth = cv2.GaussianBlur(edges, (21, 21), 0)
            
            # Method 2: Gradient-based depth (high gradients = closer)
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            gradient_depth = (gradient_magnitude / gradient_magnitude.max() * 255).astype(np.uint8)
            
            # Method 3: Focus-based depth (sharp regions = closer)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            focus_depth = np.abs(laplacian)
            focus_depth = (focus_depth / focus_depth.max() * 255).astype(np.uint8)
            
            # Combine methods (weighted average)
            combined = (0.3 * edge_depth.astype(np.float32) + 
                       0.4 * gradient_depth.astype(np.float32) + 
                       0.3 * focus_depth.astype(np.float32))
            
            # Invert so closer = brighter
            depth_map = (255 - combined).astype(np.uint8)
            
            # Smooth the result
            depth_map = cv2.bilateralFilter(depth_map, 9, 75, 75)
            
            return depth_map
        
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process image - convert to PIL Image for transformers
            from PIL import Image
            pil_image = Image.fromarray(rgb_frame)
            inputs = self.processor(images=pil_image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Predict depth
            with torch.no_grad():
                outputs = self.model(**inputs)
                predicted_depth = outputs.predicted_depth
            
            # Interpolate to original size
            prediction = torch.nn.functional.interpolate(
                predicted_depth.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False,
            )
            
            # Convert to numpy and normalize
            depth_map = prediction.squeeze().cpu().numpy()
            depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
            depth_map = (depth_map * 255).astype(np.uint8)
            
            return depth_map
        except Exception as e:
            print(f"Error in depth estimation: {e}")
            return np.zeros(frame.shape[:2], dtype=np.uint8)


class ObjectDetector:
    """Object detection using YOLO"""
    
    def __init__(self, model_size: str = "n"):
        """
        Initialize YOLO object detector
        
        Args:
            model_size: "n" (nano, fastest), "s" (small), "m" (medium), 
                       "l" (large), "x" (xlarge, most accurate)
        """
        self.model_size = model_size
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load YOLO model"""
        try:
            from ultralytics import YOLO
            
            model_name = f"yolov8{self.model_size}.pt"
            print(f"Loading YOLO model: {model_name}")
            self.model = YOLO(model_name)
            print("YOLO model loaded successfully")
        except ImportError:
            print("Error: ultralytics not installed. Install with: pip install ultralytics")
            print("Or use: pip install --user ultralytics")
            self.model = None
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            self.model = None
    
    def detect(self, frame: np.ndarray, conf_threshold: float = 0.25) -> List[Dict]:
        """
        Detect objects in frame
        
        Args:
            frame: BGR image from camera
            conf_threshold: Confidence threshold for detections
            
        Returns:
            List of detections with bbox, confidence, class_id, class_name
        """
        if self.model is None:
            return []
        
        try:
            results = self.model(frame, conf=conf_threshold, verbose=False)
            detections = []
            
            for result in results:
                boxes = result.boxes
                for i in range(len(boxes)):
                    box = boxes[i]
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    cls_name = self.model.names[cls_id]
                    
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': conf,
                        'class_id': cls_id,
                        'class_name': cls_name
                    })
            
            return detections
        except Exception as e:
            print(f"Error in object detection: {e}")
            return []


class RobotPerception:
    """Combined object detection and depth estimation for robotics"""
    
    def __init__(self, 
                 depth_model: str = "MiDaS_small",
                 detection_model: str = "n",
                 camera_id: int = 0):
        """
        Initialize robot perception system
        
        Args:
            depth_model: Depth estimation model type
            detection_model: YOLO model size
            camera_id: Camera device ID
        """
        self.depth_estimator = DepthEstimator(depth_model)
        self.object_detector = ObjectDetector(detection_model)
        self.camera_id = camera_id
        self.cap = None
        self.fps_counter = []
    
    def initialize_camera(self, width: int = 640, height: int = 480) -> bool:
        """Initialize camera capture"""
        try:
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                print(f"Failed to open camera {self.camera_id}")
                return False
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            print(f"Camera initialized: {width}x{height}")
            return True
        except Exception as e:
            print(f"Error initializing camera: {e}")
            return False
    
    def get_depth_at_point(self, depth_map: np.ndarray, x: int, y: int, 
                          radius: int = 5) -> float:
        """Get average depth value at a point (for object center)"""
        h, w = depth_map.shape
        y_min = max(0, y - radius)
        y_max = min(h, y + radius)
        x_min = max(0, x - radius)
        x_max = min(w, x + radius)
        
        region = depth_map[y_min:y_max, x_min:x_max]
        return float(np.mean(region)) if region.size > 0 else 0.0
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """
        Process frame for object detection and depth estimation
        
        Returns:
            (annotated_frame, depth_map, detections_with_depth)
        """
        # Get detections
        detections = self.object_detector.detect(frame)
        
        # Get depth map
        depth_map = self.depth_estimator.estimate_depth(frame)
        
        # Annotate frame
        annotated = frame.copy()
        detections_with_depth = []
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            # Get depth at object center
            depth_value = self.get_depth_at_point(depth_map, center_x, center_y)
            relative_depth = depth_value / 255.0  # Normalize to 0-1
            
            det['depth'] = depth_value
            det['relative_depth'] = relative_depth
            detections_with_depth.append(det)
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label with depth
            label = f"{det['class_name']} {det['confidence']:.2f} | D:{relative_depth:.2f}"
            cv2.putText(annotated, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Draw center point
            cv2.circle(annotated, (center_x, center_y), 5, (0, 0, 255), -1)
        
        return annotated, depth_map, detections_with_depth
    
    def run(self, display: bool = True):
        """Run main perception loop"""
        if not self.initialize_camera():
            return
        
        print("Starting perception loop. Press 'q' to quit, 's' to save frame")
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to read frame")
                break
            
            # Process frame
            annotated, depth_map, detections = self.process_frame(frame)
            
            # Calculate FPS
            frame_count += 1
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps = 30 / elapsed
                print(f"FPS: {fps:.2f}, Detections: {len(detections)}")
                start_time = time.time()
            
            if display:
                # Display results
                depth_colored = cv2.applyColorMap(depth_map, cv2.COLORMAP_JET)
                
                # Resize for display
                display_frame = np.hstack([
                    cv2.resize(annotated, (640, 480)),
                    cv2.resize(depth_colored, (640, 480))
                ])
                
                cv2.imshow('Robot Perception - Detection | Depth', display_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite(f'frame_{int(time.time())}.jpg', annotated)
                cv2.imwrite(f'depth_{int(time.time())}.jpg', depth_map)
                print("Frame saved")
        
        self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Robot Perception System')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID')
    parser.add_argument('--depth-model', type=str, default='MiDaS_small',
                       choices=['MiDaS_small', 'DPT_Large', 'DPT_Hybrid'],
                       help='Depth estimation model')
    parser.add_argument('--detection-model', type=str, default='n',
                       choices=['n', 's', 'm', 'l', 'x'],
                       help='YOLO model size')
    parser.add_argument('--no-display', action='store_true',
                       help='Disable display window')
    
    args = parser.parse_args()
    
    # Create perception system
    perception = RobotPerception(
        depth_model=args.depth_model,
        detection_model=args.detection_model,
        camera_id=args.camera
    )
    
    # Run
    perception.run(display=not args.no_display)


if __name__ == "__main__":
    main()

