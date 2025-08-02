"""
Shared camera manager for Google Assistant AI
Handles camera access for both the main interface and AI vision tools
"""
import cv2
import numpy as np
import platform
import base64
import threading
import time

class SharedCameraManager:
    def __init__(self):
        self.camera = None
        self.is_running = False
        self.last_frame = None
        self.error_message = None
        self.lock = threading.Lock()
        
        # Initialize with a starting frame
        self.last_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(self.last_frame, "Press 'Start Webcam' to begin", (50, 240), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    def initialize_camera(self):
        """Initialize the camera with optimized settings"""
        with self.lock:
            if self.camera is not None:
                return True
                
            print("📷 Attempting to initialize camera...")
            
            # Try different backends based on the operating system
            backends_to_try = []
            if platform.system() == "Linux":
                backends_to_try = [cv2.CAP_V4L2, cv2.CAP_GSTREAMER, cv2.CAP_ANY]
            elif platform.system() == "Windows":
                backends_to_try = [cv2.CAP_DSHOW, cv2.CAP_ANY]
            else:  # macOS
                backends_to_try = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
            
            for backend in backends_to_try:
                for camera_index in [0, 1, 2]:
                    print(f"🔍 Trying camera index {camera_index} with backend {backend}...")
                    try:
                        test_camera = cv2.VideoCapture(camera_index, backend)
                        
                        if test_camera.isOpened():
                            # Set buffer size to 1 before testing read (Linux fix)
                            test_camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                            
                            # Give camera time to initialize
                            time.sleep(0.5)
                            
                            # Try to read a few frames to ensure camera is working
                            success_count = 0
                            for attempt in range(5):
                                ret, frame = test_camera.read()
                                if ret and frame is not None and frame.size > 0:
                                    success_count += 1
                                time.sleep(0.1)
                            
                            if success_count >= 2:  # At least 2 successful reads
                                self.camera = test_camera
                                print(f"✅ Successfully initialized camera at index {camera_index} with backend {backend}")
                                
                                # Optimize camera settings
                                self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                                self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                                self.camera.set(cv2.CAP_PROP_FPS, 15)  # Lower FPS for stability
                                self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                                
                                # Linux-specific V4L2 optimizations
                                if platform.system() == "Linux" and backend == cv2.CAP_V4L2:
                                    self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
                                
                                self.error_message = None
                                return True
                            else:
                                print(f"❌ Camera {camera_index} opened but cannot read frames consistently")
                                test_camera.release()
                        else:
                            print(f"❌ Cannot open camera {camera_index} with backend {backend}")
                            
                    except Exception as e:
                        print(f"❌ Error with camera {camera_index}, backend {backend}: {e}")
                        continue
            
            # If we get here, no camera worked
            self.error_message = "No working camera found. Try checking camera permissions or restart the application."
            print(self.error_message)
            return False
    
    def start_webcam(self):
        """Start the webcam feed"""
        self.is_running = True
        
        if not self.initialize_camera():
            print(f"❌ Failed to initialize camera: {self.error_message}")
            return self._create_error_image(self.error_message or "Camera initialization failed")
        
        return self.get_frame()
    
    def stop_webcam(self):
        """Stop the webcam feed"""
        with self.lock:
            print("⏹️ Stopping webcam...")
            self.is_running = False
            
            if self.camera is not None:
                try:
                    self.camera.release()
                    print("✅ Camera released successfully")
                except Exception as e:
                    print(f"❌ Error releasing camera: {e}")
                finally:
                    self.camera = None
    
    def get_frame(self):
        """Get current webcam frame"""
        if not self.is_running:
            return self.last_frame
        
        if self.camera is None:
            return self._create_error_image("Camera not initialized")
        
        with self.lock:
            try:
                # For Linux V4L2, try multiple reads to clear buffer issues
                max_attempts = 3
                for attempt in range(max_attempts):
                    ret, frame = self.camera.read()
                    
                    if ret and frame is not None and frame.size > 0:
                        # Verify frame is valid (not empty or corrupted)
                        if frame.shape[0] > 0 and frame.shape[1] > 0:
                            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            self.last_frame = frame
                            return frame
                    
                    # If first attempt failed, try to clear buffer
                    if attempt < max_attempts - 1:
                        # Clear any buffered frames
                        for _ in range(2):
                            self.camera.read()
                        time.sleep(0.05)  # Small delay between attempts
                
                # If all attempts failed, return error
                error_msg = "Failed to read valid frame from camera"
                print(error_msg)
                return self._create_error_image(error_msg)
                        
            except Exception as e:
                error_msg = f"Error getting webcam frame: {str(e)}"
                print(error_msg)
                return self._create_error_image(error_msg)
    
    def capture_image_for_ai(self) -> str:
        """Capture image for AI analysis and return as base64"""
        if self.last_frame is not None:
            try:
                # Convert RGB back to BGR for encoding
                frame_bgr = cv2.cvtColor(self.last_frame, cv2.COLOR_RGB2BGR)
                ret, buf = cv2.imencode('.jpg', frame_bgr)
                if ret:
                    print("✅ Using current webcam frame for AI analysis")
                    return base64.b64encode(buf).decode('utf-8')
            except Exception as e:
                print(f"❌ Error encoding frame for AI: {e}")
        
        # If no current frame, try to get one
        frame = self.get_frame()
        if frame is not None:
            try:
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                ret, buf = cv2.imencode('.jpg', frame_bgr)
                if ret:
                    return base64.b64encode(buf).decode('utf-8')
            except Exception as e:
                print(f"❌ Error encoding new frame for AI: {e}")
        
        raise RuntimeError("❌ Could not capture webcam image for AI analysis")
    
    def _create_error_image(self, error_text):
        """Create an error image with the error message"""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        color = (255, 255, 255)  # White text
        thickness = 1
        
        # Split text into lines
        y = 50
        for i, line in enumerate(error_text.split('\n')):
            if i > 6:  # Don't show more than 7 lines
                break
            cv2.putText(img, line, (20, y), font, font_scale, color, thickness, cv2.LINE_AA)
            y += 40
        
        return img

# Global camera manager instance
camera_manager = SharedCameraManager() 