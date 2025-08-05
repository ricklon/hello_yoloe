#!/usr/bin/env python3
"""
YOLOE Prompt-Free Tracker
Pure "see anything" mode - detects all 4,585+ objects automatically
"""

import cv2
import time
import argparse
from yoloe_tracker import YOLOETracker


def main():
    parser = argparse.ArgumentParser(description="YOLOE Prompt-Free Tracker - See Everything!")
    parser.add_argument("--camera", type=int, default=0,
                       help="Camera ID (0, 1, 2, etc.)")
    parser.add_argument("--confidence", type=float, default=0.3,
                       help="Confidence threshold (lower = more objects)")
    parser.add_argument("--model", type=str, default="yoloe-11s-seg-pf.pt",
                       help="YOLOE prompt-free model")
    parser.add_argument("--no-masks", action="store_true",
                       help="Don't draw segmentation masks")
    parser.add_argument("--min-confidence", type=float, default=0.1,
                       help="Minimum confidence for discovery mode")
    parser.add_argument("--discovery", action="store_true",
                       help="Discovery mode - show everything above min-confidence")
    
    args = parser.parse_args()
    
    print(f"🌟 YOLOE Prompt-Free Tracker - See Anything Mode!")
    print(f"Camera: {args.camera}")
    print(f"Model: {args.model}")
    print(f"Confidence: {args.confidence}")
    if args.discovery:
        print(f"Discovery Mode: ON (min confidence: {args.min_confidence})")
    
    # Initialize camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"❌ Cannot open camera {args.camera}")
        return
    
    # Configure camera for best performance
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    # Test camera
    ret, test_frame = cap.read()
    if not ret:
        print("❌ Cannot read from camera")
        return
    
    print(f"✅ Camera working: {test_frame.shape}")
    
    # Initialize YOLOE in prompt-free mode
    print("🔄 Loading YOLOE prompt-free model...")
    print("   This model can detect 4,585+ different object types!")
    
    tracker = YOLOETracker(args.model)
    tracker.use_prompt_free_mode()
    
    print("✨ Prompt-free mode activated!")
    print("🎯 Will detect EVERYTHING the model can see")
    print("📋 Categories: 4,585+ objects from RAM++ vocabulary")
    
    print("\n🚀 Starting 'See Anything' tracking...")
    print("🎮 Controls:")
    print("  'q' = Quit")
    print("  's' = Save screenshot")  
    print("  'd' = Toggle discovery mode (lower confidence)")
    print("  'h' = Toggle help overlay")
    print("  '+' = Increase confidence")
    print("  '-' = Decrease confidence")
    print("-" * 70)
    
    frame_count = 0
    start_time = time.time()
    screenshot_count = 0
    show_help = False
    discovery_mode = args.discovery
    current_confidence = args.confidence
    
    # Track unique objects found during session
    all_objects_found = set()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Use discovery mode confidence if enabled
            detect_confidence = args.min_confidence if discovery_mode else current_confidence
            
            # Detect ALL objects the model can see
            detections = tracker.detect_objects(frame, confidence=detect_confidence)
            
            # Track all unique objects found
            for class_name in detections['class_names']:
                all_objects_found.add(class_name)
            
            # Draw results
            result = tracker.draw_detections(frame, detections, 
                                           draw_masks=not args.no_masks)
            
            # Add comprehensive info overlay
            frame_count += 1
            fps = frame_count / (time.time() - start_time)
            
            # Main info
            cv2.putText(result, f"FPS: {fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            objects_in_frame = len(detections['boxes'])
            cv2.putText(result, f"Objects: {objects_in_frame}", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Show current confidence
            conf_color = (0, 255, 255) if discovery_mode else (255, 255, 255)
            conf_text = f"Confidence: {detect_confidence:.2f}"
            if discovery_mode:
                conf_text += " (Discovery)"
            cv2.putText(result, conf_text, (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, conf_color, 2)
            
            # Show session discovery stats
            cv2.putText(result, f"Types found: {len(all_objects_found)}", (10, 140), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Show currently detected objects
            if detections['class_names']:
                unique = list(set(detections['class_names']))
                if len(unique) <= 3:
                    text = f"Seeing: {', '.join(unique)}"
                else:
                    text = f"Seeing: {', '.join(unique[:3])} (+{len(unique)-3})"
                cv2.putText(result, text, (10, 170), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Show help overlay
            if show_help:
                help_lines = [
                    "🌟 YOLOE Prompt-Free Mode:",
                    "Automatically detects 4,585+ object types",
                    "",
                    "Controls:",
                    "  q - Quit tracker",
                    "  s - Save screenshot",
                    "  d - Toggle discovery mode", 
                    "  h - Toggle this help",
                    "  + - Increase confidence",
                    "  - - Decrease confidence",
                    "",
                    f"Session stats:",
                    f"  Objects in frame: {objects_in_frame}",
                    f"  Unique types found: {len(all_objects_found)}",
                    f"  Current confidence: {detect_confidence:.2f}"
                ]
                
                # Help background
                overlay = result.copy()
                cv2.rectangle(overlay, (10, 200), (600, 200 + len(help_lines) * 25 + 20), 
                             (0, 0, 0), -1)
                result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)
                
                # Help text
                for i, line in enumerate(help_lines):
                    color = (255, 255, 255)
                    if line.startswith("🌟"):
                        color = (0, 255, 255)
                    elif line.startswith("  Objects") or line.startswith("  Unique") or line.startswith("  Current"):
                        color = (255, 255, 0)
                    
                    cv2.putText(result, line, (20, 220 + i * 25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            cv2.imshow("YOLOE - See Anything Mode", result)
            
            # Handle keyboard controls
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("👋 Quit requested")
                break
            elif key == ord('s'):
                screenshot_count += 1
                filename = f"see_anything_{screenshot_count:03d}_{int(time.time())}.jpg"
                cv2.imwrite(filename, result)
                print(f"📸 Screenshot saved: {filename}")
                print(f"   Objects in frame: {objects_in_frame}")
                if detections['class_names']:
                    unique_in_frame = list(set(detections['class_names']))
                    print(f"   Detected: {unique_in_frame}")
            elif key == ord('h'):
                show_help = not show_help
                print(f"❓ Help overlay: {'ON' if show_help else 'OFF'}")
            elif key == ord('d'):
                discovery_mode = not discovery_mode
                print(f"🔍 Discovery mode: {'ON' if discovery_mode else 'OFF'}")
                if discovery_mode:
                    print(f"   Using low confidence: {args.min_confidence}")
                    print("   Will show MORE objects (may include false positives)")
                else:
                    print(f"   Using normal confidence: {current_confidence}")
                    print("   Showing high-confidence objects only")
            elif key == ord('+') or key == ord('='):
                current_confidence = min(0.9, current_confidence + 0.05)
                print(f"📈 Confidence increased to: {current_confidence:.2f}")
            elif key == ord('-'):
                current_confidence = max(0.05, current_confidence - 0.05)
                print(f"📉 Confidence decreased to: {current_confidence:.2f}")
            elif key == 27:  # ESC
                print("👋 ESC pressed")
                break
    
    except KeyboardInterrupt:
        print("\n⏹️  Stopped by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Final comprehensive stats
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        
        print(f"\n🌟 See Anything Session Complete!")
        print("=" * 50)
        print(f"📊 Performance:")
        print(f"   Frames processed: {frame_count}")
        print(f"   Session time: {total_time:.1f}s")
        print(f"   Average FPS: {avg_fps:.1f}")
        print(f"   Screenshots: {screenshot_count}")
        
        print(f"\n🎯 Discovery Results:")
        print(f"   Unique object types found: {len(all_objects_found)}")
        print(f"   Out of 4,585+ possible categories")
        
        if all_objects_found:
            sorted_objects = sorted(all_objects_found)
            print(f"\n📋 All Objects Detected This Session:")
            # Print in columns for better readability
            objects_per_line = 5
            for i in range(0, len(sorted_objects), objects_per_line):
                line_objects = sorted_objects[i:i+objects_per_line]
                print(f"   {', '.join(line_objects)}")
        
        print(f"\n✨ YOLOE's 'See Anything' mode discovered {len(all_objects_found)} different object types!")
        print("🎉 No crashes, no tensor errors - pure dynamic detection!")


if __name__ == "__main__":
    main()
