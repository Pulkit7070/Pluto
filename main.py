import cv2
import gradio as gr
import numpy as np
from contextlib import redirect_stdout
import io
import sys
import platform
from camera_manager import camera_manager

# For backward compatibility, expose camera manager attributes
camera = None
is_running = False
last_frame = camera_manager.last_frame
error_message = None

def create_error_image(error_text):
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

# Camera initialization is now handled by the shared camera manager

def start_webcam():
    """Start the webcam feed using shared camera manager"""
    global is_running, last_frame
    
    print("Starting webcam...")
    is_running = True
    camera_manager.is_running = True
    
    frame = camera_manager.start_webcam()
    last_frame = frame
    print("Webcam started successfully!")
    return frame

def stop_webcam():
    """Stop the webcam feed using shared camera manager"""
    global is_running, last_frame
    
    is_running = False
    camera_manager.stop_webcam()
    last_frame = camera_manager.last_frame
    return last_frame

def get_webcam_frame():
    """Get current webcam frame using shared camera manager"""
    global last_frame
    
    frame = camera_manager.get_frame()
    last_frame = frame
    return frame

def check_camera_permissions():
    """Check if camera permissions are available"""
    try:
        # Try to list available cameras
        available_cameras = []
        for i in range(3):  # Check first 3 camera indices
            if platform.system() == "Windows":
                cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            else:
                cap = cv2.VideoCapture(i)
                
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    available_cameras.append(i)
                cap.release()
        
        print(f"Available cameras: {available_cameras}")
        return available_cameras
        
    except Exception as e:
        print(f"Error checking camera permissions: {e}")
        return []

# Diagnostic function
def diagnose_camera_issues():
    """Comprehensive camera diagnostics"""
    print("=== CAMERA DIAGNOSTICS ===")
    
    # System information
    print(f"System: {platform.system()} {platform.release()}")
    print(f"Python version: {sys.version.split()[0]}")
    print(f"OpenCV version: {cv2.__version__}")
    
    # Check available cameras
    available_cameras = check_camera_permissions()
    print(f"Detected cameras: {available_cameras}")
    
    # Camera permission guidance
    if platform.system() == "Windows":
        print("\nWindows Camera Permissions:")
        print("1. Go to Settings → Privacy & Security → Camera")
        print("2. Ensure 'Camera access' is ON")
        print("3. Ensure 'Let apps access your camera' is ON")
        print("4. Make sure Python/your IDE has camera access")
    elif platform.system() == "Darwin":  # macOS
        print("\nmacOS Camera Permissions:")
        print("1. Go to System Preferences → Security & Privacy → Privacy")
        print("2. Select Camera from the left sidebar")
        print("3. Check the box next to your Python IDE or Terminal")
    else:  # Linux
        print("\nLinux Camera Access:")
        print("1. Check permissions with: v4l2-ctl --list-devices")
        print("2. Ensure user is in the 'video' group: sudo usermod -aG video $USER")
    
    # Try to open default camera
    print("\nTesting camera index 0:")
    try:
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(0)
            
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print("✓ Camera opens and reads frames successfully!")
                print(f"  Frame dimensions: {frame.shape[1]}x{frame.shape[0]}")
            else:
                print("✗ Camera opens but cannot read frames")
            cap.release()
        else:
            print("✗ Cannot open camera index 0")
    except Exception as e:
        print(f"✗ Error testing camera: {e}")
    
    print("=== END DIAGNOSTICS ===")

def get_diagnostic_report():
    """Capture diagnostic output as a string"""
    f = io.StringIO()
    with redirect_stdout(f):
        # Suppress OpenCV errors during diagnostics
        original_stderr = sys.stderr
        sys.stderr = io.StringIO()
        try:
            diagnose_camera_issues()
        finally:
            # Restore stderr
            sys.stderr = original_stderr
    return f.getvalue()

# Import AI agent and voice functionality
try:
    from ai_agent import ask_agent
    AI_AVAILABLE = True
    print("✅ AI Agent loaded successfully")
except ImportError as e:
    AI_AVAILABLE = False
    print(f"⚠️ AI Agent not available: {e}")

try:
    from speech_to_text import record_audio, transcribe_with_groq
    from text_to_speech import text_to_speech_with_elevenlabs_enhanced, text_to_speech_with_gtts_enhanced
    VOICE_AVAILABLE = True
    print("✅ Voice functionality loaded successfully")
except ImportError as e:
    VOICE_AVAILABLE = False
    print(f"⚠️ Voice functionality not available: {e}")

def chat_with_jack(message, history):
    """Chat with Jack AI assistant"""
    if not AI_AVAILABLE:
        return history + [{"role": "user", "content": message}, {"role": "assistant", "content": "❌ AI Agent not available. Check your API keys."}]
    
    if not message.strip():
        return history
    
    try:
        # Get response from Jack
        response = ask_agent(message)
        # Add to chat history in new format
        history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": response}]
        return history
    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": error_msg}]
        return history

def record_voice_message():
    """Record voice input and transcribe to text"""
    if not VOICE_AVAILABLE:
        return "❌ Voice functionality not available"
    
    try:
        audio_file = "voice_input.mp3"
        print("🎤 Recording voice input...")
        
        # Record audio using your existing function
        record_audio(audio_file, timeout=10, phrase_time_limit=30)
        
        # Transcribe using your existing function
        print("🔤 Transcribing speech...")
        transcribed_text = transcribe_with_groq(audio_file)
        
        print(f"📝 Transcribed: {transcribed_text}")
        return transcribed_text
        
    except Exception as e:
        error_msg = f"❌ Voice recording error: {str(e)}"
        print(error_msg)
        return error_msg

def speak_response(text):
    """Convert text response to speech and play it"""
    if not VOICE_AVAILABLE:
        print("❌ Voice functionality not available")
        return "❌ Voice functionality not available"
    
    if not text.strip():
        return "No text to speak"
    
    try:
        audio_file = "voice_response.mp3"
        print(f"🔊 Speaking: {text[:50]}...")
        
        # Use your existing TTS function (try ElevenLabs first, fallback to gTTS)
        text_to_speech_with_elevenlabs_enhanced(text, audio_file)
        
        return "✅ Response spoken successfully"
        
    except Exception as e:
        try:
            # Fallback to gTTS if ElevenLabs fails
            print("Falling back to Google TTS...")
            text_to_speech_with_gtts_enhanced(text, audio_file)
            return "✅ Response spoken successfully (using Google TTS)"
        except Exception as e2:
            error_msg = f"❌ Speech synthesis error: {str(e2)}"
            print(error_msg)
            return error_msg

def full_voice_conversation(history):
    """Complete voice conversation: record → transcribe → AI response → speak"""
    if not VOICE_AVAILABLE or not AI_AVAILABLE:
        error_msg = "❌ Voice or AI functionality not available"
        return history, error_msg
    
    try:
        # Step 1: Record voice
        yield history, "🎤 Recording... Speak now!"
        
        audio_file = "voice_input.mp3"
        print("🎤 Recording voice input for conversation...")
        record_audio(audio_file, timeout=10, phrase_time_limit=30)
        
        # Step 2: Transcribe
        yield history, "🔤 Transcribing your message..."
        transcribed_text = transcribe_with_groq(audio_file)
        print(f"📝 Transcribed: {transcribed_text}")
        
        if transcribed_text.startswith("❌"):
            yield history, transcribed_text
            return
        
        # Step 3: Get AI response
        yield history, f"🤖 Jack is thinking about: '{transcribed_text[:50]}...'"
        response = ask_agent(transcribed_text)
        
        # Step 4: Update chat history
        new_history = history + [
            {"role": "user", "content": transcribed_text}, 
            {"role": "assistant", "content": response}
        ]
        
        # Step 5: Speak the response
        yield new_history, "🔊 Jack is responding..."
        speak_status = speak_response(response)
        
        # Final status
        final_status = f"✅ Conversation complete!\n" \
                      f"You: {transcribed_text[:30]}{'...' if len(transcribed_text) > 30 else ''}\n" \
                      f"Jack: {response[:30]}{'...' if len(response) > 30 else ''}"
        
        yield new_history, final_status
        
    except Exception as e:
        error_msg = f"❌ Conversation error: {str(e)}"
        print(error_msg)
        yield history, error_msg

# Gradio Interface
with gr.Blocks(title="🤖 Jack - Google Assistant AI", css="footer {visibility: hidden}") as demo:
    gr.Markdown("# 🤖 Jack - Your AI Assistant")
    gr.Markdown("*Witty, clever, and helpful AI with vision capabilities*")
    
    with gr.Row():
        # Left side - Camera
        with gr.Column(scale=1):
            gr.Markdown("## 📷 Camera Feed")
            webcam_feed = gr.Image(
                label="Live Camera", 
                value=last_frame,
                height=480,
                width=640
            )
            
            with gr.Row():
                start_btn = gr.Button("🚀 Start Webcam", variant="primary")
                stop_btn = gr.Button("⏹️ Stop Webcam", variant="secondary")
            
            diag_btn = gr.Button("🔍 Run Diagnostics", variant="secondary")
            diag_output = gr.Textbox(label="Diagnostics Report", lines=8, interactive=False)
        
        # Right side - Chat
        with gr.Column(scale=1):
            gr.Markdown("## 💬 Chat with Jack")
            
            chatbot = gr.Chatbot(
                value=[],
                label="Conversation",
                height=400,
                show_label=False,
                type="messages"  # Fix deprecation warning
            )
            
            with gr.Row():
                msg_input = gr.Textbox(
                    label="Message",
                    placeholder="Ask Jack anything! Try: 'Do I have a beard?' or 'Tell me a joke'",
                    scale=4
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)
            
            # Voice controls
            with gr.Row():
                talk_btn = gr.Button("🎙️ Talk with Jack", variant="primary", scale=2)
                clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary", scale=1)
            
            with gr.Row():
                voice_btn = gr.Button("🎤 Record Only", variant="secondary", scale=1, size="sm")
                speak_btn = gr.Button("🔊 Speak Last", variant="secondary", scale=1, size="sm")
            
            # Status display for voice operations
            voice_status = gr.Textbox(
                label="Voice Status",
                value="Ready for conversation - Click 'Talk with Jack' and speak!",
                interactive=False,
                lines=1
            )
            
            # Example prompts
            gr.Markdown("### 💡 Try voice conversation:")
            gr.Markdown("*Click '🎙️ Talk with Jack' and say:*")
            with gr.Row():
                example1 = gr.Button("👤 Do I have a beard?", size="sm")
                example2 = gr.Button("👀 What do you see?", size="sm")
                example3 = gr.Button("😄 Tell me a joke", size="sm")
    
    # Real-time updates using gr.Timer for newer Gradio versions
    timer = gr.Timer(value=0.1)  # 100ms = 0.1 seconds
    timer.tick(
        fn=lambda: get_webcam_frame(),
        inputs=None,
        outputs=webcam_feed
    )
    
    # Webcam button actions
    start_btn.click(
        fn=start_webcam,
        inputs=None,
        outputs=webcam_feed
    )
    
    stop_btn.click(
        fn=stop_webcam,
        inputs=None,
        outputs=webcam_feed
    )
    
    diag_btn.click(
        fn=get_diagnostic_report,
        inputs=None,
        outputs=diag_output
    )
    
    # Chat functionality
    def send_message(message, history):
        # Clear input and update chat
        new_history = chat_with_jack(message, history)
        return "", new_history
    
    def clear_chat():
        return []
    
    # Chat event handlers
    send_btn.click(
        fn=send_message,
        inputs=[msg_input, chatbot],
        outputs=[msg_input, chatbot]
    )
    
    msg_input.submit(
        fn=send_message,
        inputs=[msg_input, chatbot],
        outputs=[msg_input, chatbot]
    )
    
    clear_btn.click(
        fn=clear_chat,
        inputs=None,
        outputs=chatbot
    )
    
    # Voice functionality
    def handle_voice_input(history):
        """Handle voice recording and transcription"""
        # Update status
        yield history, "🎤 Recording... Speak now!"
        
        # Record and transcribe
        transcribed = record_voice_message()
        
        if transcribed.startswith("❌"):
            yield history, transcribed
        else:
            # Send the transcribed message
            new_history = chat_with_jack(transcribed, history)
            yield new_history, f"✅ Voice input: '{transcribed[:50]}...'" if len(transcribed) > 50 else f"✅ Voice input: '{transcribed}'"
    
    def handle_speak_response(history):
        """Speak the last assistant response"""
        if not history:
            return "❌ No conversation to speak"
        
        # Find the last assistant message
        last_response = None
        for msg in reversed(history):
            if msg.get("role") == "assistant":
                last_response = msg.get("content", "")
                break
        
        if not last_response:
            return "❌ No assistant response to speak"
        
        # Speak the response
        status = speak_response(last_response)
        return status
    
    # Main voice conversation handler
    talk_btn.click(
        fn=full_voice_conversation,
        inputs=[chatbot],
        outputs=[chatbot, voice_status]
    )
    
    # Individual voice event handlers (for advanced users)
    voice_btn.click(
        fn=handle_voice_input,
        inputs=[chatbot],
        outputs=[chatbot, voice_status]
    )
    
    speak_btn.click(
        fn=handle_speak_response,
        inputs=[chatbot],
        outputs=[voice_status]
    )
    
    # Example button handlers
    example1.click(
        lambda: "Do I have a beard?",
        outputs=[msg_input]
    ).then(
        fn=send_message,
        inputs=[msg_input, chatbot],
        outputs=[msg_input, chatbot]
    )
    
    example2.click(
        lambda: "What do you see?",
        outputs=[msg_input]
    ).then(
        fn=send_message,
        inputs=[msg_input, chatbot],
        outputs=[msg_input, chatbot]
    )
    
    example3.click(
        lambda: "Tell me a joke",
        outputs=[msg_input]
    ).then(
        fn=send_message,
        inputs=[msg_input, chatbot],
        outputs=[msg_input, chatbot]
    )

if __name__ == "__main__":
    # Instead of running diagnostics directly, launch the Gradio app
    demo.launch()