# Streaming Guide - Remote Camera Access

This setup allows you to stream camera feeds to another machine over the network.

## Two Options

1. **Simple Camera Server** (`simple_camera_server.py`) - Just raw camera feed, no models, ultra fast
2. **Full Perception Server** (`camera_server.py`) - Object detection + depth estimation (heavy computation)

## Architecture

```
[Camera] → [Server Machine] → [Network] → [Client Machine]
           (Heavy Compute)                 (Lightweight Display)
```

## Setup

### 1. Install Additional Dependencies

On the **server machine** (where camera is connected):

```bash
source venv/bin/activate
pip install flask requests
```

On the **client machine** (your viewing machine):

```bash
pip install opencv-python requests numpy
```

### 2. Start the Server

#### Option A: Simple Camera Feed (No Models - Recommended for just streaming)

On the **server machine** (with camera):

```bash
# No virtual environment needed - just needs opencv and flask
pip install opencv-python flask
python simple_camera_server.py
```

#### Option B: Full Perception (Object Detection + Depth)

On the **server machine** (with camera):

```bash
source venv/bin/activate
python camera_server.py
```

Options:
```bash
# Custom port
python camera_server.py --port 8080

# Different camera
python camera_server.py --camera 1

# Use faster models for better performance
python camera_server.py --depth-model MiDaS_small --detection-model n
```

The server will show:
```
🤖 Robot Perception Streaming Server
📹 Camera: 0
🌐 Server running on:
   Local:   http://localhost:5000
   Network: http://0.0.0.0:5000

📺 Stream URLs:
   Detection: http://localhost:5000/video_feed
   Depth:     http://localhost:5000/depth_feed
   Stats:     http://localhost:5000/stats
   Web UI:    http://localhost:5000/
```

### 3. Connect from Client

#### Option A: Web Browser (Easiest)

Just open in any browser:
```
http://SERVER_IP:5000
```

Replace `SERVER_IP` with:
- `localhost` or `127.0.0.1` if same machine
- The server's IP address (e.g., `192.168.1.100`) if different machine

#### Option B: Python Client

**For simple camera feed:**
```bash
pip install opencv-python requests numpy
python simple_camera_client.py --server http://SERVER_IP:5000
```

**For full perception stream:**
```bash
python camera_client.py --server http://SERVER_IP:5000
```

Options:
```bash
# View only detection stream
python camera_client.py --server http://192.168.1.100:5000 --stream detection

# View only depth stream
python camera_client.py --server http://192.168.1.100:5000 --stream depth

# View both (default)
python camera_client.py --server http://192.168.1.100:5000 --stream both
```

## Finding Server IP Address

### On Server Machine:

**macOS/Linux:**
```bash
ifconfig | grep "inet " | grep -v 127.0.0.1
```

**Windows:**
```bash
ipconfig
```

Look for the IP address (usually starts with `192.168.x.x` or `10.x.x.x`)

## Performance Tips

### For Better Streaming Performance:

1. **Use faster models on server:**
   ```bash
   python camera_server.py --depth-model MiDaS_small --detection-model n
   ```

2. **Lower resolution:**
   ```bash
   python camera_server.py --width 320 --height 240
   ```

3. **Reduce JPEG quality** (edit `camera_server.py`, line with `cv2.IMWRITE_JPEG_QUALITY`)

### For Better Network Performance:

1. **Use wired connection** instead of WiFi
2. **Same network**: Ensure server and client are on same LAN
3. **Firewall**: Allow port 5000 (or your custom port) through firewall

## API Endpoints

The server provides these HTTP endpoints:

- `GET /` - Web UI with both streams
- `GET /video_feed` - MJPEG stream of detection view
- `GET /depth_feed` - MJPEG stream of depth map
- `GET /stats` - JSON with FPS and detection count
- `GET /detections` - JSON with current detections

### Example: Get Stats

```bash
curl http://SERVER_IP:5000/stats
```

Returns:
```json
{
  "fps": 15.3,
  "detections": 3,
  "frame_count": 153
}
```

### Example: Get Detections

```bash
curl http://SERVER_IP:5000/detections
```

Returns:
```json
{
  "detections": [
    {
      "class_name": "person",
      "confidence": 0.85,
      "bbox": [100, 150, 300, 400],
      "depth": 0.42
    }
  ],
  "timestamp": 1234567890.123
}
```

## Use Cases

### 1. Remote Monitoring
Run server on robot/edge device, view from laptop/desktop

### 2. Multiple Viewers
Multiple clients can connect to same server simultaneously

### 3. Integration
Use API endpoints to integrate with other systems (ROS, web apps, etc.)

### 4. Mobile Viewing
Open web UI on phone/tablet browser

## Troubleshooting

### "Connection refused"
- Check server is running
- Verify IP address and port
- Check firewall settings

### "Slow/laggy stream"
- Use faster models (`MiDaS_small`, `YOLOv8n`)
- Lower resolution
- Check network bandwidth
- Use wired connection

### "No frames received"
- Check camera is working on server
- Verify server logs for errors
- Check network connectivity

### "Port already in use"
```bash
# Use different port
python camera_server.py --port 8080
```

## Security Note

⚠️ **Warning**: This server has no authentication. Only use on trusted networks!

For production use, add:
- Authentication
- HTTPS/SSL
- Rate limiting
- Access control


