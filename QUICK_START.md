# Quick Start Guide

## Installation

Since you're on macOS with an externally-managed Python environment, use one of these methods:

### Option 1: Install with --user flag (Recommended)

```bash
pip install --user -r requirements.txt
```

### Option 2: Use the installation script

```bash
chmod +x install_dependencies.sh
./install_dependencies.sh
```

### Option 3: Create a virtual environment (Best practice)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Fixing the Current Issues

### 1. Install ultralytics

```bash
pip install --user ultralytics
```

### 2. Fix Depth Model

The code has been updated to use the correct HuggingFace model names:
- `Intel/dpt-beit-base-384` (for MiDaS_small)
- `Intel/dpt-large-beit-512` (for DPT_Large)

If you still get errors, the code will automatically fall back to OpenCV-based depth estimation.

### 3. Install transformers (for depth models)

```bash
pip install --user transformers torch torchvision
```

## Running the Code

```bash
# Basic usage
python camera_detection.py

# With specific models
python camera_detection.py --depth-model MiDaS_small --detection-model n

# Autonomous navigation example
python robotics_example.py
```

## What Works Without Dependencies

The code has been updated with better fallbacks:
- **Depth estimation**: Falls back to OpenCV-based method if transformers fails
- **Object detection**: Will show error but won't crash if ultralytics isn't installed

## Troubleshooting

### "No module named 'ultralytics'"
```bash
pip install --user ultralytics
```

### "Model identifier not found" (depth models)
The code will automatically use OpenCV fallback. For better results, install transformers:
```bash
pip install --user transformers
```

### Camera not detected
Try different camera IDs:
```bash
python camera_detection.py --camera 1
```

