# YOLOE Object Tracking App

A basic object tracking application using YOLOE (Real-Time Seeing Anything) - an advanced open-vocabulary object detection and segmentation model.

## Features

- **Multiple Prompt Modes**: 
  - Text prompts: Detect objects by specifying class names
  - Visual prompts: Show the model what to look for with reference images
  - Prompt-free: Use built-in vocabulary of 1200+ categories
- **Real-time Detection**: Process webcam feed or video files
- **Instance Segmentation**: Get pixel-precise object masks
- **Flexible Input**: Support for webcam, video files, or image sequences
- **Save Output**: Export tracked video with annotations

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

### Prerequisites

1. Install uv:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Clone or create your project directory:
```bash
mkdir yoloe-tracker
cd yoloe-tracker
```

### Setup

1. Initialize the project:
```bash
uv init
```

2. Add the main dependencies:
```bash
uv add ultralytics opencv-python numpy pillow torch torchvision
```

3. Add development dependencies (optional):
```bash
uv add --dev pytest black flake8 mypy
```

4. Install the project:
```bash
uv sync
```

## Usage

### Basic Usage

**Webcam tracking (default):**
```bash
uv run python yoloe_tracker.py
```

**Webcam with specific objects:**
```bash
uv run python yoloe_tracker.py --classes person car bicycle
```

**High-resolution webcam:**
```bash
uv run python yoloe_tracker.py --webcam-resolution 1280x720 --fps 30
```

**Multiple webcams:**
```bash
uv run python yoloe_tracker.py --source 1 --classes person  # Second webcam
```

**Process a video file:**
```bash
uv run python yoloe_tracker.py --source path/to/video.mp4
```

### Command Line Options

- `--source`: Video source (0=default webcam, 1=second webcam, or path to video/image file)
- `--webcam-resolution`: Webcam resolution (e.g., 640x480, 1280x720, 1920x1080)
- `--fps`: Webcam FPS (frames per second)
- `--model`: YOLOE model path (default: "yoloe-11s-seg.pt")
- `--confidence`: Confidence threshold (default: 0.3)
- `--classes`: List of classes to detect (text prompt mode)
- `--prompt-free`: Use prompt-free mode with built-in vocabulary
- `--no-masks`: Don't draw segmentation masks
- `--save`: Save output video to file

### Examples

**Webcam Text Prompts:**
```bash
uv run python yoloe_tracker.py --classes person car bus bicycle --confidence 0.5
```

**High-Quality Webcam:**
```bash
uv run python yoloe_tracker.py --webcam-resolution 1920x1080 --fps 30 --model yoloe-11l-seg.pt
```

**Webcam Prompt-Free Mode:**
```bash
uv run python yoloe_tracker.py --prompt-free --webcam-resolution 1280x720
```

**Multiple Webcam Support:**
```bash
uv run python yoloe_tracker.py --source 1 --classes person  # Use second webcam
```

**Webcam Demo Scripts:**
```bash
uv run python webcam_demo.py  # Interactive webcam demo with multiple modes
```

**Process and Save Video**:
```bash
uv run python yoloe_tracker.py --source input.mp4 --save output.mp4 --classes person vehicle
```

**High Quality Detection**:
```bash
uv run python yoloe_tracker.py --model yoloe-11l-seg.pt --confidence 0.4
```

## YOLOE Models

The app supports different YOLOE model sizes:

### Text/Visual Prompt Models
- `yoloe-11s-seg.pt` - Small, fastest
- `yoloe-11m-seg.pt` - Medium, balanced
- `yoloe-11l-seg.pt` - Large, most accurate

### Prompt-Free Models  
- `yoloe-11s-seg-pf.pt` - Small, prompt-free
- `yoloe-11m-seg-pf.pt` - Medium, prompt-free
- `yoloe-11l-seg-pf.pt` - Large, prompt-free

Models are automatically downloaded on first use.

## Programming Interface

You can also use the `YOLOETracker` class programmatically:

```python
from yoloe_tracker import YOLOETracker
import cv2

# Initialize tracker
tracker = YOLOETracker("yoloe-11s-seg.pt")

# Set text prompts
tracker.set_text_prompts(["person", "car", "bicycle"])

# Process frame
frame = cv2.imread("image.jpg")
detections = tracker.detect_objects(frame, confidence=0.3)
result = tracker.draw_detections(frame, detections)

# Display result
cv2.imshow("Result", result)
cv2.waitKey(0)
```

### Visual Prompts Example

```python
import numpy as np

# Set visual prompts using bounding boxes from reference image
tracker.set_visual_prompts(
    image_path="reference.jpg",
    bboxes=[[100, 100, 200, 300]],  # [x1, y1, x2, y2]
    class_ids=[0],
    class_names=["target_object"]
)

# Now detect similar objects in other images
results = tracker.detect_objects(new_image)
```

## YOLOE Capabilities

YOLOE offers several advantages over traditional YOLO models:

1. **Open Vocabulary**: Detect any object by describing it with text
2. **Visual Prompting**: Show examples of what to find
3. **Zero Overhead**: Same speed as regular YOLO when not using prompts
4. **Instance Segmentation**: Get precise pixel-level masks
5. **Real-time Performance**: 300+ FPS on GPU, ~64 FPS on mobile

## Requirements

- Python 3.8+
- NVIDIA GPU recommended (CPU supported but slower)
- 4-8GB VRAM for optimal performance
- Webcam or video files for input

### macOS Specific Requirements

- **Camera Permissions**: Grant camera access in System Preferences > Privacy & Security > Camera
- **Terminal Permissions**: Make sure your terminal app has camera access
- **No Conflicting Apps**: Close other apps using the camera (Zoom, Skype, etc.)

If you encounter camera issues on macOS, run the diagnostic tool:
```bash
uv run python macos_camera_check.py
```

## Controls

- Press `q` to quit the application
- Detections are shown with bounding boxes and confidence scores
- Segmentation masks are overlaid in semi-transparent colors

## Troubleshooting

**Model Download Issues**: Models are downloaded automatically. If download fails, check your internet connection.

**Performance Issues**: 
- Use smaller models (yoloe-11s) for faster processing
- Reduce confidence threshold
- Lower input resolution
- Use GPU if available

**Memory Issues**:
- Use smaller batch sizes
- Close other applications
- Use smaller model variants

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Acknowledgments

- [Ultralytics](https://ultralytics.com/) for the YOLOE implementation
- [YOLOE authors](https://arxiv.org/abs/2503.07465) for the original research
- [Astral](https://astral.sh/) for the uv package manager