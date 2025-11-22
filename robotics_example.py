"""
Example robotics integration for obstacle avoidance and navigation
"""

from camera_detection import RobotPerception
import numpy as np


class RobotController:
    """Simple robot controller using perception data"""
    
    def __init__(self, perception: RobotPerception):
        self.perception = perception
        self.safe_depth_threshold = 0.3  # Objects closer than this are obstacles
        self.target_classes = ['person', 'dog', 'cat']  # Objects to follow
    
    def get_navigation_command(self, detections: list) -> dict:
        """
        Generate navigation command from detections
        
        Returns:
            dict with 'action', 'steer', 'speed', 'obstacle_detected'
        """
        if not detections:
            return {
                'action': 'forward',
                'steer': 0.0,
                'speed': 0.5,
                'obstacle_detected': False
            }
        
        # Find obstacles (close objects)
        obstacles = [
            d for d in detections 
            if d['relative_depth'] < self.safe_depth_threshold
        ]
        
        # Find targets (objects to follow)
        targets = [
            d for d in detections 
            if d['class_name'] in self.target_classes
        ]
        
        if obstacles:
            # Obstacle avoidance: steer away from closest obstacle
            closest_obstacle = min(obstacles, key=lambda x: x['relative_depth'])
            bbox = closest_obstacle['bbox']
            obstacle_center_x = (bbox[0] + bbox[2]) / 2
            
            # Steer away from obstacle
            image_width = 640  # Adjust based on your camera resolution
            image_center = image_width / 2
            offset = (obstacle_center_x - image_center) / image_center
            
            # Steer in opposite direction
            steer = -np.sign(offset) * min(abs(offset) * 2, 1.0)
            
            return {
                'action': 'avoid',
                'steer': steer,
                'speed': 0.2,  # Slow down
                'obstacle_detected': True,
                'obstacle_type': closest_obstacle['class_name']
            }
        
        elif targets:
            # Object following: steer toward target
            closest_target = min(targets, key=lambda x: x['relative_depth'])
            bbox = closest_target['bbox']
            target_center_x = (bbox[0] + bbox[2]) / 2
            
            image_width = 640
            image_center = image_width / 2
            offset = (target_center_x - image_center) / image_center
            
            # Adjust speed based on distance
            depth = closest_target['relative_depth']
            speed = max(0.1, min(0.8, depth * 2))  # Closer = slower
            
            return {
                'action': 'follow',
                'steer': offset,
                'speed': speed,
                'obstacle_detected': False,
                'target_type': closest_target['class_name'],
                'target_depth': depth
            }
        
        else:
            # No obstacles or targets: proceed forward
            return {
                'action': 'forward',
                'steer': 0.0,
                'speed': 0.5,
                'obstacle_detected': False
            }


def run_autonomous_loop():
    """Run autonomous navigation loop"""
    # Initialize perception
    perception = RobotPerception(
        depth_model="MiDaS_small",  # Fast for real-time
        detection_model="n",  # Nano for speed
        camera_id=0
    )
    
    if not perception.initialize_camera():
        print("Failed to initialize camera")
        return
    
    # Initialize controller
    controller = RobotController(perception)
    
    print("Starting autonomous navigation loop...")
    print("Press 'q' to quit")
    
    import cv2
    
    while True:
        ret, frame = perception.cap.read()
        if not ret:
            break
        
        # Process frame
        annotated, depth_map, detections = perception.process_frame(frame)
        
        # Get navigation command
        command = controller.get_navigation_command(detections)
        
        # Display command
        info_text = [
            f"Action: {command['action']}",
            f"Steer: {command['steer']:.2f}",
            f"Speed: {command['speed']:.2f}",
            f"Obstacles: {command['obstacle_detected']}"
        ]
        
        y_offset = 30
        for i, text in enumerate(info_text):
            cv2.putText(annotated, text, (10, y_offset + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Here you would send command to your robot
        # Example: robot.set_velocity(command['speed'], command['steer'])
        
        # Display
        depth_colored = cv2.applyColorMap(depth_map, cv2.COLORMAP_JET)
        display_frame = np.hstack([
            cv2.resize(annotated, (640, 480)),
            cv2.resize(depth_colored, (640, 480))
        ])
        
        cv2.imshow('Autonomous Navigation', display_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    perception.cleanup()


if __name__ == "__main__":
    run_autonomous_loop()

