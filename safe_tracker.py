#!/usr/bin/env python3
"""
Safe YOLOE Object Tracker
Version with robust error handling and safe dynamic changes
"""

import cv2
import time
import argparse
import threading
import sys
from yoloe_tracker import YOLOETracker


class SafeTracker:
    """Wrapper for YOLOETracker with additional safety measures"""
    
    def __init__(self, model_path):
        self.tracker = YOLOETracker(model_path)
        self.last_good_classes = ["person"]  # Fallback
        self.error_count = 0
        self.max_errors = 5
        
    def safe_set_classes(self, classes):
        """Safely set classes with fallback"""
        if not classes:
            print("⚠️  Empty class list, keeping current classes")
            return False
            
        try:
            self.tracker.set_text_prompts(classes)
            self.last_good_classes = classes.copy()
            self.error_count = 0
            return True
        except Exception as e:
            print(f"❌ Error setting classes {classes}: {e}")
            self.error_count += 1
            
            if self.error_count < self.max_errors:
                print(f"🔄 Reverting to last good classes: {self.last_good_classes}")
                try:
                    self.tracker.set_text_prompts(self.last_good_classes)
                    return False
                except Exception as fallback_error:
                    print(f"❌ Fallback also failed: {fallback_error}")
            
            return False
    
    def safe_detect(self, image, confidence):
        """Safely detect objects with error recovery"""
        try:
            return self.tracker.detect_objects(image, confidence)
        except Exception as e:
            print(f"❌ Detection failed: {e}")
            self.error_count += 1
            
            if self.error_count >= self.max_errors:
                print("🚨 Too many errors, reinitializing tracker...")
                try:
                    # Reinitialize tracker
                    model_path = self.tracker.model.model_name if hasattr(self.tracker.model, 'model_name') else "yoloe-11s-seg.pt"
                    self.tracker = YOLOETracker(model_path)
                    self.tracker.set_text_prompts(self.last_good_classes)
                    self.error_count = 0
                except Exception as init_error:
                    print(f"❌ Reinitialization failed: {init_error}")
            
            # Return empty results
            return {
                'boxes': [],
                'masks': [],
                'classes': [],
                'confidences': [],
                'class_names': []
            }


def get_input_thread(safe_tracker, running_flag):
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
                    current_classes = getattr(safe_tracker.tracker, 'current_classes', []) or []
                    updated_classes = list(set(current_classes + new_classes))
                    if safe_tracker.safe_set_classes(updated_classes):
                        print(f"✅ Now tracking: {updated_classes}")
                    
            elif user_input.lower().startswith('set '):
                # Replace classes: "set person laptop"
                new_classes = user_input[4:].split()
                if new_classes and safe_tracker.safe_set_classes(new_classes):
                    print(f"✅ Now tracking: {new_classes}")
                    
            elif user_input.lower() == 'reset':
                # Reset to default
                if safe_tracker.safe_set_classes(["person"]):
                    print("✅ Reset to tracking: person")
                    
            elif user_input.lower() == 'list':
                # Show current classes
                current = getattr(safe_tracker.tracker, 'current_classes', [])
                print(f"📋 Currently tracking: {current if current else 'None'}")
                print(f"🔄 Last good classes: {safe_tracker.last_good_classes}")
                print(f"⚠️  Error count: {safe_tracker.error_count}/{safe_tracker.max_errors}")
                
            elif user_input.lower() == 'help':
                print("\n🎮 Text Commands:")
                print("  add <objects>  - Add objects (e.g., 'add car bicycle')")
                print("  set <objects>  - Replace objects (e.g., 'set person laptop')")
                print("  reset         - Reset to default (person)")
                print("  list          - Show current status")
                print("  help          - Show this help")
                print("  quit/q        - Exit tracker")
                print("\n💡 Keyboard: 'q'=quit, 's'=screenshot, 'h'=help")
                
            else:
                # Try to set as new tracking classes
                new_classes = user_input.split()
                if new_classes and safe_tracker.safe_set_classes(new_classes):
                    print(f"✅ Now tracking: {new_classes}")
                    
        except EOFError:
            break
        except Exception as e:
            print(f"Input error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Safe YOLOE Object Tracker")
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
    
    print(f"🛡️  Safe YOLOE Tracker")
    print(f"Camera: {args.camera}")
    print(f"Model: {args.model}")
    print(f"Confidence: {args.confidence}")
    
    # Initialize camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"❌ Cannot open camera {args.camera}")
        return
    
    # Configure camera
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    # Test camera
    ret, test_frame = cap.read()
    if not ret:
        print("❌ Cannot read from camera")
        return
    
    print(f"✅ Camera working: {test_frame.shape}")
    
    # Initialize safe tracker
    print("🔄 Loading YOLOE...")
    safe_tracker = SafeTracker(args.model)
    
    # Set initial mode
    if args.prompt_free:
        safe_tracker.tracker.use_prompt_free_mode()
        print(f"📋 Mode: Prompt-free (1200+ categories)")
        enable_text_input = False
    else:
        safe_tracker.safe_set_classes(args.classes)
        print(f"📋 Mode: Text prompts with error recovery")
        print(f"🎯 Tracking: {args.classes}")
        enable_text_input = True
    
    print("\n🚀 Starting safe tracking...")
    print("🛡️  Features: Auto-recovery, error handling, safe class changes")
    print("🎮 Controls:")
    print("  Keyboard: 'q'=quit, 's'=screenshot, 'h'=help, 'r'=reset")
    if enable_text_input:
        print("  Text: Type commands and press Enter")
        print("        Examples: 'car bicycle', 'add laptop', 'reset'")
    print("-" * 60)
    
    frame_count = 0
    start_time = time.time()
    screenshot_count = 0
    show_help = False
    running_flag = [True]
    error_display_time = 0
    last_error_msg = ""
    
    # Start input thread
    input_thread = None
    if enable_text_input:
        input_thread = threading.Thread(target=get_input_thread, 
                                       args=(safe_tracker, running_flag), 
                                       daemon=True)
        input_thread.start()
    
    try:
        while running_flag[0]:
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Detect objects with error recovery
            detections = safe_tracker.safe_detect(frame, args.confidence)
            
            # Draw results
            try:
                result = safe_tracker.tracker.draw_detections(frame, detections, 
                                                            draw_masks=not args.no_masks)
            except Exception as draw_error:
                print(f"⚠️  Drawing error: {draw_error}")
                result = frame.copy()  # Use original frame
            
            # Add info overlay
            frame_count += 1
            fps = frame_count / (time.time() - start_time)
            
            # Main info
            cv2.putText(result, f"FPS: {fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(result, f"Objects: {len(detections.get('boxes', []))}", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Show tracking status
            current_classes = getattr(safe_tracker.tracker, 'current_classes', [])
            if current_classes:
                mode_text = f"Tracking: {', '.join(current_classes[:3])}"
                if len(current_classes) > 3:
                    mode_text += f" (+{len(current_classes)-3})"
                color = (255, 255, 255)
            else:
                mode_text = "Mode: Prompt-free"
                color = (255, 255, 255)
                
            cv2.putText(result, mode_text, (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Show error status if recent errors
            if safe_tracker.error_count > 0:
                error_text = f"Errors: {safe_tracker.error_count}/{safe_tracker.max_errors}"
                error_color = (0, 165, 255) if safe_tracker.error_count < 3 else (0, 0, 255)
                cv2.putText(result, error_text, (10, 140), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, error_color, 2)
            
            # Show detected classes
            if detections.get('class_names'):
                unique = list(set(detections['class_names']))
                text = f"Detected: {', '.join(unique[:3])}"
                if len(unique) > 3:
                    text += f" (+{len(unique)-3})"
                cv2.putText(result, text, (10, 170), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Show help overlay
            if show_help:
                help_lines = [
                    "🛡️  Safe Controls:",
                    "  q - Quit tracker",
                    "  s - Screenshot", 
                    "  h - Toggle help",
                    "  r - Reset to 'person'"
                ]
                if enable_text_input:
                    help_lines.extend([
                        "Text commands:",
                        "  'car bike' - Track these",
                        "  'add phone' - Add to current",
                        "  'reset' - Reset to defaults",
                        "  'list' - Show status"
                    ])
                
                # Help background
                overlay = result.copy()
                cv2.rectangle(overlay, (10, 200), (450, 200 + len(help_lines) * 25 + 20), 
                             (0, 0, 0), -1)
                result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)
                
                # Help text
                for i, line in enumerate(help_lines):
                    cv2.putText(result, line, (20, 220 + i * 25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow("Safe YOLOE Tracker", result)
            
            # Handle keyboard shortcuts
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("👋 Quit requested")
                running_flag[0] = False
                break
            elif key == ord('s'):
                screenshot_count += 1
                filename = f"safe_screenshot_{screenshot_count:03d}_{int(time.time())}.jpg"
                cv2.imwrite(filename, result)
                print(f"📸 Screenshot saved: {filename}")
            elif key == ord('h'):
                show_help = not show_help
                print(f"❓ Help overlay: {'ON' if show_help else 'OFF'}")
            elif key == ord('r') and enable_text_input:
                # Reset to default
                if safe_tracker.safe_set_classes(["person"]):
                    print("🔄 Reset to tracking: person")
            elif key == 27:  # ESC
                print("👋 ESC pressed")
                running_flag[0] = False
                break
    
    except KeyboardInterrupt:
        print("\n⏹️  Stopped by user")
        running_flag[0] = False
    
    finally:
        # Cleanup
        running_flag[0] = False
        time.sleep(0.1)  # Let input thread finish
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Final stats
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        print(f"\n📊 Final Stats:")
        print(f"   Frames: {frame_count}")
        print(f"   Time: {total_time:.1f}s")
        print(f"   Avg FPS: {avg_fps:.1f}")
        print(f"   Screenshots: {screenshot_count}")
        print(f"   Total errors: {safe_tracker.error_count}")
        print(f"   Final classes: {getattr(safe_tracker.tracker, 'current_classes', [])}")


if __name__ == "__main__":
    main()
