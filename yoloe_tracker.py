#!/usr/bin/env python3
"""
YOLOE Object Tracking App
A basic application for tracking objects using YOLOE (Real-Time Seeing Anything)
"""

import cv2
import numpy as np
import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Union
import time

try:
    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
except ImportError:
    print("Error: ultralytics package not found. Install with: uv add ultralytics")
    sys.exit(1)


class YOLOETracker:
    """YOLOE-based object tracker with multiple prompt modes"""
    
    def __init__(self, model_path: str = "yoloe-11s-seg.pt"):
        """
        Initialize YOLOE tracker
        
        Args:
            model_path: Path to YOLOE model weights
        """
        print(f"Loading YOLOE model: {model_path}")
        self.model = YOLOE(model_path)
        self.current_classes = None
        self.prompt_mode = "text"  # "text", "visual", or "prompt_free"
        self.visual_prompts = None
        self.colors = self._generate_colors(100)
        
    def _generate_colors(self, num_colors: int) -> List[Tuple[int, int, int]]:
        """Generate distinct colors for different object classes"""
        colors = []
        for i in range(num_colors):
            hue = int(180 * i / num_colors)
            color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
            colors.append(tuple(int(c) for c in color))
        return colors
    
    def set_text_prompts(self, class_names: List[str]):
        """
        Set text prompts for object detection
        
        Args:
            class_names: List of class names to detect (e.g., ["person", "car", "bus"])
        """
        print(f"Setting text prompts: {class_names}")
        try:
            self.prompt_mode = "text"
            self.current_classes = class_names
            text_embeddings = self.model.get_text_pe(class_names)
            self.model.set_classes(class_names, text_embeddings)
        except ImportError as e:
            if "clip" in str(e).lower():
                print("\n❌ Error: CLIP is required for text prompts but not installed.")
                print("Solutions:")
                print("1. Run: uv run python setup_clip.py")
                print("2. Or use prompt-free mode: --prompt-free")
                print("3. Or install manually: uv add 'git+https://github.com/openai/CLIP.git'")
                raise ImportError("CLIP not available for text prompts") from e
            else:
                raise
        
    def set_visual_prompts(self, image_path: str, bboxes: List[List[float]], 
                          class_ids: List[int], class_names: List[str]):
        """
        Set visual prompts for object detection
        
        Args:
            image_path: Path to reference image
            bboxes: List of bounding boxes [x1, y1, x2, y2] in the reference image
            class_ids: List of class IDs corresponding to each bbox
            class_names: List of class names for display
        """
        print(f"Setting visual prompts from: {image_path}")
        self.prompt_mode = "visual"
        self.current_classes = class_names
        self.visual_prompts = {
            'bboxes': np.array(bboxes),
            'cls': np.array(class_ids)
        }
        self.reference_image = image_path
        
    def use_prompt_free_mode(self):
        """Use YOLOE's built-in vocabulary (prompt-free mode)"""
        print("Using prompt-free mode with built-in vocabulary")
        self.prompt_mode = "prompt_free"
        self.current_classes = None
        # Load prompt-free model if not already loaded
        if not self.model.model_name.endswith("-pf.pt"):
            print("Loading prompt-free model...")
            self.model = YOLOE("yoloe-11s-seg-pf.pt")
    
    def detect_objects(self, image: np.ndarray, confidence: float = 0.3) -> Dict:
        """
        Detect objects in the given image
        
        Args:
            image: Input image as numpy array
            confidence: Confidence threshold for detection
            
        Returns:
            Dictionary containing detection results
        """
        if self.prompt_mode == "text":
            if self.current_classes is None:
                raise ValueError("No text prompts set. Use set_text_prompts() first.")
            results = self.model.predict(image, conf=confidence, verbose=False)
            
        elif self.prompt_mode == "visual":
            if self.visual_prompts is None:
                raise ValueError("No visual prompts set. Use set_visual_prompts() first.")
            results = self.model.predict(
                image,
                visual_prompts=self.visual_prompts,
                refer_image=self.reference_image,
                predictor=YOLOEVPSegPredictor,
                conf=confidence,
                verbose=False
            )
            
        elif self.prompt_mode == "prompt_free":
            results = self.model.predict(image, conf=confidence, verbose=False)
            
        else:
            raise ValueError(f"Invalid prompt mode: {self.prompt_mode}")
        
        return self._process_results(results[0])
    
    def _process_results(self, result) -> Dict:
        """Process YOLOE results into a standard format"""
        detections = {
            'boxes': [],
            'masks': [],
            'classes': [],
            'confidences': [],
            'class_names': []
        }
        
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            
            for i, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
                detections['boxes'].append(box)
                detections['confidences'].append(conf)
                detections['classes'].append(cls_id)
                
                # Get class name
                if self.current_classes and cls_id < len(self.current_classes):
                    class_name = self.current_classes[cls_id]
                elif hasattr(result, 'names') and cls_id in result.names:
                    class_name = result.names[cls_id]
                else:
                    class_name = f"class_{cls_id}"
                
                detections['class_names'].append(class_name)
        
        # Add masks if available
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()
            # Convert to list for easier handling
            detections['masks'] = [masks[i] for i in range(masks.shape[0])]
        else:
            detections['masks'] = []
        
        return detections
    
    def draw_detections(self, image: np.ndarray, detections: Dict, 
                       draw_masks: bool = True) -> np.ndarray:
        """
        Draw detection results on the image
        
        Args:
            image: Input image
            detections: Detection results from detect_objects()
            draw_masks: Whether to draw segmentation masks
            
        Returns:
            Image with drawn detections
        """
        result_image = image.copy()
        
        # Debug info
        num_detections = len(detections['boxes'])
        num_masks = len(detections['masks'])
        
        # Draw masks first (if available and requested)
        if draw_masks and num_masks > 0:
            try:
                mask_overlay = result_image.copy()
                for i, mask in enumerate(detections['masks']):
                    if i >= num_detections:  # Safety check
                        break
                    color = self.colors[i % len(self.colors)]
                    # Resize mask to match image dimensions
                    mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
                    mask_bool = mask_resized > 0.5
                    mask_overlay[mask_bool] = color
                
                # Blend with original image
                result_image = cv2.addWeighted(result_image, 0.7, mask_overlay, 0.3, 0)
            except Exception as e:
                print(f"Warning: Error drawing masks: {e}")
                # Continue without masks
        
        # Draw bounding boxes and labels
        for i, (box, conf, class_name) in enumerate(zip(
            detections['boxes'], 
            detections['confidences'], 
            detections['class_names']
        )):
            x1, y1, x2, y2 = map(int, box)
            color = self.colors[i % len(self.colors)]
            
            # Draw bounding box
            cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name}: {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            # Background for label
            cv2.rectangle(
                result_image,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                color,
                -1
            )
            
            # Label text
            cv2.putText(
                result_image,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        
        return result_image


def main():
    parser = argparse.ArgumentParser(description="YOLOE Object Tracking App")
    parser.add_argument("--source", type=str, default="0", 
                       help="Video source: 0=default webcam, 1=second webcam, 'video.mp4'=video file, 'image.jpg'=image")
    parser.add_argument("--model", type=str, default="yoloe-11s-seg.pt",
                       help="YOLOE model path")
    parser.add_argument("--confidence", type=float, default=0.3,
                       help="Confidence threshold")
    parser.add_argument("--classes", type=str, nargs="+", 
                       help="Classes to detect (text prompt mode)")
    parser.add_argument("--prompt-free", action="store_true",
                       help="Use prompt-free mode")
    parser.add_argument("--no-masks", action="store_true",
                       help="Don't draw segmentation masks")
    parser.add_argument("--save", type=str,
                       help="Save output video to file")
    parser.add_argument("--webcam-resolution", type=str, default="640x480",
                       help="Webcam resolution (e.g., 640x480, 1280x720, 1920x1080)")
    parser.add_argument("--fps", type=int, default=30,
                       help="Webcam FPS (frames per second)")
    
    args = parser.parse_args()
    
    # Initialize tracker
    tracker = YOLOETracker(args.model)
    
    # Set up prompts
    if args.prompt_free:
        tracker.use_prompt_free_mode()
    elif args.classes:
        tracker.set_text_prompts(args.classes)
    else:
        # Default classes for demo
        tracker.set_text_prompts(["person", "car", "bus", "bicycle", "motorcycle"])
    
    # Set up video source
    if args.source.isdigit():
        webcam_id = int(args.source)
        cap = cv2.VideoCapture(webcam_id)
        
        # Set webcam properties for better performance
        if cap.isOpened():
            # Test if webcam is actually working
            ret, test_frame = cap.read()
            if not ret:
                print(f"Error: Webcam {webcam_id} opened but cannot read frames")
                print("This might be a permission issue on macOS.")
                print("Please check System Preferences > Security & Privacy > Camera")
                return
            
            # Parse resolution
            try:
                width, height = map(int, args.webcam_resolution.split('x'))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FPS, args.fps)
                
                # On macOS, reduce buffer size for lower latency
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                
                # Get actual resolution (may differ from requested)
                actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                actual_fps = cap.get(cv2.CAP_PROP_FPS)
                
                print(f"Webcam {webcam_id} configured: {actual_width}x{actual_height} @ {actual_fps:.1f}fps")
            except ValueError:
                print(f"Invalid resolution format: {args.webcam_resolution}. Using default.")
        else:
            print(f"Error: Cannot open webcam {webcam_id}")
            print("On macOS, make sure:")
            print("1. Camera permissions are granted")
            print("2. No other app is using the camera")
            print("3. Try a different camera ID (--source 1, --source 2, etc.)")
            return
        
    elif Path(args.source).exists():
        cap = cv2.VideoCapture(args.source)
        print(f"Loading video file: {args.source}")
    else:
        print(f"Error: Source '{args.source}' not found")
        print("Available sources:")
        print("  0, 1, 2, ... = webcam devices")
        print("  path/to/video.mp4 = video file")
        print("  path/to/image.jpg = image file")
        return
    
    if not cap.isOpened():
        print("Error: Could not open video source")
        return
    
    # Set up video writer if saving
    writer = None
    if args.save:
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.save, fourcc, fps, (width, height))
    
    print("Starting object tracking. Press 'q' to quit, 's' to save screenshot.")
    print(f"Source: {'Webcam ' + args.source if args.source.isdigit() else args.source}")
    print(f"Mode: {tracker.prompt_mode}")
    if tracker.current_classes:
        print(f"Tracking classes: {tracker.current_classes}")
    
    frame_count = 0
    start_time = time.time()
    screenshot_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect objects
            detections = tracker.detect_objects(frame, confidence=args.confidence)
            
            # Draw results
            result_frame = tracker.draw_detections(
                frame, detections, draw_masks=not args.no_masks
            )
            
            # Add FPS info
            frame_count += 1
            if frame_count % 30 == 0:  # Update every 30 frames
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                
            # Always show current FPS estimate
            elapsed = time.time() - start_time
            current_fps = frame_count / elapsed if elapsed > 0 else 0
            cv2.putText(
                result_frame,
                f"FPS: {current_fps:.1f} | Objects: {len(detections['boxes'])}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            
            # Show frame
            cv2.imshow("YOLOE Object Tracking", result_frame)
            
            # Save frame if requested
            if writer:
                writer.write(result_frame)
            
            # Check for quit or screenshot
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save screenshot
                screenshot_count += 1
                screenshot_name = f"yoloe_screenshot_{screenshot_count:03d}.jpg"
                cv2.imwrite(screenshot_name, result_frame)
                print(f"Screenshot saved: {screenshot_name}")
                
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        # Print statistics
        elapsed = time.time() - start_time
        avg_fps = frame_count / elapsed if elapsed > 0 else 0
        print(f"\nProcessed {frame_count} frames in {elapsed:.2f}s")
        print(f"Average FPS: {avg_fps:.2f}")


if __name__ == "__main__":
    main()
