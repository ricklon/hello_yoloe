#!/usr/bin/env python3
"""
Simple YOLOE Object Tracker
Streamlined version with dynamic controls
"""

import cv2
import time
import argparse
import threading
import sys
from yoloe_tracker import YOLOETracker


def get_input_thread(tracker, running_flag):
    """Thread for handling text input while tracking"""
    while running_flag[0]:
        try:
            user_input = input().strip()
            if not user_input or not running_flag[0]:
                continue
                
            if user_input.lower() in ['quit', 'exit', 'q']:
                running_flag[0] = False
                break
            elif user_input.lower().startswith('add '):
                # Add new classes: "add car bicycle"
                new_classes = user_input[4:].split()
                if new_classes:
                    current_classes = getattr(tracker, 'current_classes', []) or []
                    updated_classes = list(set(current_classes + new_classes))
                    tracker.set_text_prompts(updated_classes)
                    print(f"✅ Now tracking: {updated_classes}")
            elif user_input.lower().startswith('set '):
                # Replace classes: "set person laptop"
                new_classes = user_input[4:].split()
                if new_classes:
                    tracker.set_text_prompts(new_classes)
                    print(f"✅ Now tracking: {new_classes}")
            elif user_input.lower() == 'list':
                # Show current classes
                current = getattr(tracker, 'current_classes', [])
                print(f"📋 Currently tracking: {current if current else 'None'}")
            elif user_input.lower() == 'help':
                print("\n🎮 Text Commands:")
                print("  add <objects>  - Add objects (e.g., 'add car bicycle')")
                print("  set <objects>  - Replace objects (e.g., 'set person laptop')")
                print("  list          - Show current objects")
                print("  help          - Show this help")
                print("  quit/q        - Exit tracker")
                print("\n💡 Keyboard shortcuts: 'q'=quit, 's'=screenshot, 'h'=help, 'c'=clear")
            else:
                # Try to set as new tracking classes
                new_classes = user_input.split()
                if new_classes:
                    tracker.set_text_prompts(new_classes)
                    print(f"✅ Now tracking: {new_classes}")
                    
        except EOFError:
            break
        except Exception as e:
            print(f"Input error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Simple YOLOE Object Tracker")
    parser.add_argument("--classes", type=str, nargs="+", default=["person"],
                       help="Initial classes to detect")
    parser.add_argument("--camera", type=int, default=0,
                       help="Camera ID (0, 1, 2, etc.)")
    parser.add_argument("--confidence", type=float, default=0.4,
                       help="Confidence threshold")
    parser.add_argument("--model", type=str, default="yoloe-11s-seg.pt",
                       help="YOLOE model")
    parser.add_argument("--no-masks", action="store_true",
                       help="Don't draw segmentation masks")
    parser.add_argument("--prompt-free", action="store_true",
                       help="Use prompt-free mode")
    
    args = parser.parse_args()
    
    print(f"🎯 Simple YOLOE Tracker")
    print(f"Camera: {args.camera}")
    print(f"Model: {args.model}")
    print(f"Confidence: {args.confidence}")
    
    # Initialize camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"❌ Cannot open camera {args.camera}")
        return
    
    # Configure camera
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency
    
    # Test camera
    ret, test_frame = cap.read()
    if not ret:
        print("❌ Cannot read from camera")
        return
    
    print(f"✅ Camera working: {test_frame.shape}")
    
    # Initialize tracker
    print("🔄 Loading YOLOE...")
    tracker = YOLOETracker(args.model)
    
    # Set mode
    if args.prompt_free:
        tracker.use_prompt_free_mode()
        print(f"📋 Mode: Prompt-free (1200+ categories)")
        enable_text_input = False
    else:
        tracker.set_text_prompts(args.classes)
        print(f"📋 Mode: Text prompts")
        print(f"🎯 Tracking: {args.classes}")
        enable_text_input = True
    
    print("\n🚀 Starting tracking...")
    print("🎮 Controls:")
    print("  Keyboard: 'q'=quit, 's'=screenshot, 'h'=help, 'c'=clear objects")
    if enable_text_input:
        print("  Text: Type new objects and press Enter")
        print("        Examples: 'car bicycle', 'add laptop', 'set person phone'")
    print("-" * 60)
    
    frame_count = 0
    start_time = time.time()
    screenshot_count = 0
    show_help = False
    running_flag = [True]  # Use list so thread can modify it
    
    # Start input thread for dynamic text prompting
    input_thread = None
    if enable_text_input:
        input_thread = threading.Thread(target=get_input_thread, 
                                       args=(tracker, running_flag), 
                                       daemon=True)
        input_thread.start()
    
    try:
        while running_flag[0]:
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Detect objects
            detections = tracker.detect_objects(frame, confidence=args.confidence)
            
            # Draw results
            result = tracker.draw_detections(frame, detections, 
                                           draw_masks=not args.no_masks)
            
            # Add info overlay
            frame_count += 1
            fps = frame_count / (time.time() - start_time)
            
            # Main info
            cv2.putText(result, f"FPS: {fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(result, f"Objects: {len(detections['boxes'])}", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Show tracking mode and classes
            if tracker.current_classes:
                mode_text = f"Tracking: {', '.join(tracker.current_classes[:3])}"
                if len(tracker.current_classes) > 3:
                    mode_text += f" (+{len(tracker.current_classes)-3})"
            else:
                mode_text = "Mode: Prompt-free"
                
            cv2.putText(result, mode_text, (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show detected classes
            if detections['class_names']:
                unique = list(set(detections['class_names']))
                text = f"Detected: {', '.join(unique[:3])}"
                if len(unique) > 3:
                    text += f" (+{len(unique)-3})"
                cv2.putText(result, text, (10, 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Show help overlay
            if show_help:
                help_lines = [
                    "Controls:",
                    "  q - Quit",
                    "  s - Screenshot", 
                    "  h - Toggle help",
                    "  c - Clear objects"
                ]
                if enable_text_input:
                    help_lines.extend([
                        "Text input:",
                        "  'car bike' - Track these",
                        "  'add phone' - Add to current",
                        "  'set person' - Replace current"
                    ])
                
                # Semi-transparent background
                overlay = result.copy()
                cv2.rectangle(overlay, (10, 200), (400, 200 + len(help_lines) * 25 + 20), 
                             (0, 0, 0), -1)
                result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)
                
                # Help text
                for i, line in enumerate(help_lines):
                    cv2.putText(result, line, (20, 220 + i * 25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow("YOLOE Tracker", result)
            
            # Handle keyboard shortcuts
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("👋 Quit requested")
                running_flag[0] = False
                break
            elif key == ord('s'):
                screenshot_count += 1
                filename = f"screenshot_{screenshot_count:03d}_{int(time.time())}.jpg"
                cv2.imwrite(filename, result)
                print(f"📸 Screenshot saved: {filename}")
            elif key == ord('h'):
                show_help = not show_help
                print(f"❓ Help overlay: {'ON' if show_help else 'OFF'}")
            elif key == ord('c') and enable_text_input:
                # Clear current objects
                tracker.set_text_prompts([])
                print("🗑️  Cleared all tracking objects")
            elif key == 27:  # ESC key
                print("👋 ESC pressed")
                running_flag[0] = False
                break
    
    except KeyboardInterrupt:
        print("\n⏹️  Stopped by user")
        running_flag[0] = False
    
    finally:
        # Cleanup
        running_flag[0] = False
        if input_thread and input_thread.is_alive():
            # Give thread a moment to finish
            time.sleep(0.1)
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Stats
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        print(f"\n📊 Session Stats:")
        print(f"   Frames: {frame_count}")
        print(f"   Time: {total_time:.1f}s")
        print(f"   Avg FPS: {avg_fps:.1f}")
        print(f"   Screenshots: {screenshot_count}")


if __name__ == "__main__":
    main()
