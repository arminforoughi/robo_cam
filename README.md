# Hyper Camera Robot Perception System

Object detection and depth estimation for robotics autonomy using a single camera.

## Features

- **Object Detection**: YOLOv8 for real-time object detection
- **Depth Estimation**: Monocular depth estimation using MiDaS/DPT models
- **3D Localization**: Combined detection + depth for spatial understanding
- **Real-time Processing**: Optimized for robotics applications

## Model Recommendations

### Depth Estimation Models

1. **MiDaS Small** (Recommended for real-time)
   - Model: `Intel/dpt-beit-base-384`
   - Fastest inference (~30-60 FPS on GPU, ~5-10 FPS on CPU)
   - Good accuracy for robotics
   - Best for: Real-time navigation, obstacle avoidance

2. **DPT Hybrid** (Balanced)
   - Model: `Intel/dpt-hybrid-midas`
   - Better accuracy than MiDaS Small
   - Moderate speed (~15-30 FPS on GPU)
   - Best for: Precision tasks, manipulation

3. **DPT Large** (Highest accuracy)
   - Model: `Intel/dpt-large-beit-512`
   - Best depth quality
   - Slower (~5-15 FPS on GPU)
   - Best for: Offline processing, high-precision applications

**Fallback**: If depth models fail to load, the system automatically uses OpenCV-based depth estimation (edge + gradient + focus-based).

### Object Detection Models

1. **YOLOv8n (Nano)** - Fastest, good for real-time
2. **YOLOv8s (Small)** - Balanced speed/accuracy
3. **YOLOv8m (Medium)** - Better accuracy
4. **YOLOv8l (Large)** - High accuracy
5. **YOLOv8x (XLarge)** - Best accuracy, slower

### Alternative Models for Robotics

#### For Depth Estimation:
- **YOLO-Depth**: Combines YOLO detection with MiDaS depth (single model)
- **MonoDTR**: Monocular 3D object detection with depth-aware transformer
- **MonoDETR**: Depth-guided transformer for 3D detection

#### For Combined Detection + Depth:
- **YOPO (You Only Pose Once)**: Single-stage object detection + 9-DoF pose estimation
- **Depth from Motion (DfM)**: Uses camera ego-motion for depth (requires camera movement)

## Installation

### For macOS (Externally-managed Python)

```bash
# Option 1: Install with --user flag (recommended)
pip install --user -r requirements.txt

# Option 2: Use the installation script
chmod +x install_dependencies.sh
./install_dependencies.sh

# Option 3: Create virtual environment (best practice)
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Manual Installation (if needed)

```bash
# Core dependencies
pip install --user opencv-python numpy torch torchvision

# Object detection
pip install --user ultralytics

# Depth estimation
pip install --user transformers Pillow

# Visualization
pip install --user matplotlib
```

**Note**: YOLO models will download automatically on first run. Depth models will download from HuggingFace on first run.

## Usage

### Basic Usage

```bash
# Run with default settings (camera 0, MiDaS small, YOLO nano)
python camera_detection.py

# Specify camera and models
python camera_detection.py --camera 0 --depth-model MiDaS_small --detection-model n

# Use larger models for better accuracy
python camera_detection.py --depth-model DPT_Hybrid --detection-model s

# Run without display (for headless systems)
python camera_detection.py --no-display
```

### Command Line Arguments

- `--camera`: Camera device ID (default: 0)
- `--depth-model`: Depth model type (`MiDaS_small`, `DPT_Large`, `DPT_Hybrid`)
- `--detection-model`: YOLO model size (`n`, `s`, `m`, `l`, `x`)
- `--no-display`: Disable display window

### Keyboard Controls

- `q`: Quit
- `s`: Save current frame and depth map

## Integration with Robotics

### Example: Obstacle Avoidance

```python
from camera_detection import RobotPerception

perception = RobotPerception(camera_id=0)
perception.initialize_camera()

ret, frame = perception.cap.read()
annotated, depth_map, detections = perception.process_frame(frame)

# Filter obstacles by depth
obstacles = [d for d in detections if d['relative_depth'] < 0.5]  # Close objects

# Get closest obstacle
if obstacles:
    closest = min(obstacles, key=lambda x: x['relative_depth'])
    print(f"Closest obstacle: {closest['class_name']} at depth {closest['relative_depth']:.2f}")
```

### Example: Object Following

```python
# Track specific object class
target_objects = [d for d in detections if d['class_name'] == 'person']

if target_objects:
    target = target_objects[0]
    center_x = (target['bbox'][0] + target['bbox'][2]) // 2
    depth = target['relative_depth']
    
    # Calculate steering command
    image_center = frame.shape[1] // 2
    offset = (center_x - image_center) / image_center  # -1 to 1
    
    # Use offset and depth for robot control
    print(f"Steer: {offset:.2f}, Distance: {depth:.2f}")
```

## Performance Tips

1. **For Real-time Robotics**: Use `MiDaS_small` + `YOLOv8n`
2. **For Accuracy**: Use `DPT_Hybrid` + `YOLOv8s` or larger
3. **GPU Acceleration**: Models automatically use CUDA if available
4. **Frame Resolution**: Lower resolution = faster processing (default: 640x480)

## Model Files

Models are downloaded automatically:
- YOLO models: `~/.ultralytics/weights/`
- Depth models: `~/.cache/huggingface/`

## Troubleshooting

### Camera not detected
- Check camera ID: `ls /dev/video*` (Linux) or try different IDs
- Ensure camera permissions are granted

### Slow performance
- Use smaller models (`MiDaS_small`, `YOLOv8n`)
- Reduce frame resolution
- Enable GPU acceleration (CUDA)

### Poor depth estimation
- Ensure good lighting
- Use `DPT_Large` for better accuracy
- Consider stereo camera setup for better depth

## Streaming to Remote Machine

If you want to run heavy computation on one machine and view results on another:

### Quick Start

**On server machine (with camera):**
```bash
source venv/bin/activate
pip install flask requests  # If not already installed
python camera_server.py
```

**On client machine (your viewing machine):**
```bash
# Option 1: Open in web browser
# http://SERVER_IP:5000

# Option 2: Use Python client
pip install opencv-python requests numpy
python camera_client.py --server http://SERVER_IP:5000
```

See `STREAMING_GUIDE.md` for detailed instructions.

## Next Steps

1. **Calibration**: Add camera calibration for metric depth
2. **SLAM Integration**: Combine with visual SLAM (ORB-SLAM, RTAB-Map)
3. **Path Planning**: Integrate with path planning algorithms
4. **ROS Integration**: Create ROS nodes for robot integration
5. **Streaming**: Use `camera_server.py` for remote viewing

## License

MIT License - Feel free to use for your robotics projects!

