"""
Voice Cloning & Conversational AI Web App

A Streamlit web interface for voice cloning and conversational AI.
"""

import streamlit as st
import sys
from pathlib import Path
import numpy as np
import tempfile
import os
import shutil
from datetime import datetime
import time
import base64

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.tts_model import TTSModel
# Speaker encoder will be imported dynamically when needed
SPEAKER_ENCODER_AVAILABLE = False

# Try to import ConversationalAI
try:
    from conversational_ai import ConversationalAI
    CONVERSATIONAL_AI_AVAILABLE = True
except ImportError:
    CONVERSATIONAL_AI_AVAILABLE = False

from utils.text_processing import normalize_text, validate_text, split_long_text
from utils.audio_processing import process_audio_directory, save_audio

def check_tts_capabilities():
    """Check what TTS capabilities are available."""
    try:
        # Try to initialize TTS to see what backend is available
        tts = TTSModel()
        if hasattr(tts, 'use_coqui') and tts.use_coqui:
            return {
                'backend': 'coqui_tts',
                'voice_cloning': True,
                'speaker_encoder': SPEAKER_ENCODER_AVAILABLE,
                'description': 'Full voice cloning with XTTS v2 / Coqui TTS'
            }
        elif hasattr(tts, 'use_pyttsx3') and tts.use_pyttsx3:
            return {
                'backend': 'pyttsx3',
                'voice_cloning': False,
                'speaker_encoder': False,
                'description': 'Basic TTS with system voices (no voice cloning)'
            }
        else:
            return {
                'backend': 'unknown',
                'voice_cloning': False,
                'speaker_encoder': False,
                'description': 'Unknown TTS backend'
            }
    except Exception as e:
        return {
            'backend': 'none',
            'voice_cloning': False,
            'speaker_encoder': False,
            'description': f'No TTS available: {str(e)}'
        }

# Get TTS capabilities
tts_caps = check_tts_capabilities()

# Page configuration
st.set_page_config(
    page_title="Conversational AI with Voice Cloning",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #1f77b4;
        font-size: 2.5em;
        margin-bottom: 1em;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 1em;
        margin: 1em 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1em;
        margin: 1em 0;
    }
    .ethics-notice {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 5px;
        padding: 1em;
        margin: 1em 0;
        color: #721c24;
    }
</style>
""", unsafe_allow_html=True)

def display_ethics_warning():
    """Display ethics and consent warning."""
    st.markdown("""
    <div class="ethics-notice">
    <h3>⚠️ Important Ethics & Consent Notice</h3>
    <p><strong>This voice cloning system requires explicit consent from speakers.</strong></p>
    <ul>
    <li>✓ Obtain written consent before cloning any voice</li>
    <li>✓ Clearly label all AI-generated speech</li>
    <li>✓ Respect privacy laws and regulations</li>
    <li>✓ Do not use for impersonation, fraud, or deception</li>
    </ul>
    <p><em>This system is for educational and research purposes only.</em></p>
    </div>
    """, unsafe_allow_html=True)

def create_directories():
    """Create necessary directories if they don't exist."""
    Path("data/speakers").mkdir(parents=True, exist_ok=True)
    Path("outputs/embeddings").mkdir(parents=True, exist_ok=True)
    Path("outputs/audio").mkdir(parents=True, exist_ok=True)

def save_uploaded_files(uploaded_files, speaker_name):
    """Save uploaded audio files to speaker directory."""
    speaker_dir = Path("data/speakers") / speaker_name
    speaker_dir.mkdir(exist_ok=True)

    saved_files = []
    for uploaded_file in uploaded_files:
        file_path = speaker_dir / uploaded_file.name
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        saved_files.append(file_path)

    return saved_files

def train_speaker_embedding(speaker_name, progress_bar=None):
    """Train speaker embedding from audio files."""
    try:
        # Dynamically import speaker encoder
        from models.speaker_encoder import SpeakerEncoder
    except ImportError as e:
        st.error(f"Speaker encoder is not available: {e}")
        st.error("Voice cloning requires Coqui TTS and compatible SpeechBrain.")
        return None
        
    try:
        speaker_dir = Path("data/speakers") / speaker_name
        if not speaker_dir.exists():
            st.error(f"Speaker directory not found: {speaker_dir}")
            return None

        # Process audio files
        if progress_bar:
            progress_bar.progress(0.2, "Processing audio files...")

        audio_samples = process_audio_directory(speaker_dir)
        if not audio_samples:
            st.error("No valid audio files found in the speaker directory.")
            return None

        total_duration = sum(len(a) for a in audio_samples) / 22050

        if progress_bar:
            progress_bar.progress(0.4, f"Processed {len(audio_samples)} files ({total_duration:.1f}s total)")

        # Initialize speaker encoder
        if progress_bar:
            progress_bar.progress(0.6, "Loading speaker encoder...")

        encoder = SpeakerEncoder()

        # Extract and average embeddings
        if progress_bar:
            progress_bar.progress(0.8, "Extracting speaker embeddings...")

        speaker_embedding = encoder.encode_and_average(audio_samples)

        # Save embedding
        output_path = Path("outputs/embeddings") / f"{speaker_name}.npy"
        encoder.save_embedding(speaker_embedding, output_path)

        if progress_bar:
            progress_bar.progress(1.0, "Training completed!")

        return {
            "embedding_path": output_path,
            "num_files": len(audio_samples),
            "total_duration": total_duration,
            "embedding_shape": speaker_embedding.shape
        }

    except Exception as e:
        st.error(f"Error during training: {str(e)}")
        return None

def synthesize_speech(text, speaker_name=None, model_name=None, progress_bar=None):
    """Synthesize speech for given text and speaker."""
    try:
        # Validate and normalize text
        if not validate_text(text):
            st.error("Invalid text input. Please check your text.")
            return None

        normalized_text = normalize_text(text)
        text_segments = split_long_text(normalized_text, max_length=500)

        if progress_bar:
            progress_bar.progress(0.2, "Loading TTS model...")

        # Initialize TTS model
        tts_model = TTSModel(model_name=model_name) if model_name else TTSModel()

        if progress_bar:
            progress_bar.progress(0.4, "Finding speaker reference...")

        # Handle different TTS backends
        if not tts_model.use_coqui and tts_model.use_pyttsx3:
            # pyttsx3 mode - no voice cloning
            if progress_bar:
                progress_bar.progress(0.6, "Synthesizing with system TTS...")
            
            audio = tts_model.synthesize(normalized_text)
            return audio, tts_model.output_sample_rate

        # Coqui TTS mode - voice cloning available
        # Find reference audio or embedding
        embedding_path = Path("outputs/embeddings") / f"{speaker_name}.npy"
        ref_audio_dir = Path("data/speakers") / speaker_name

        audio = None

        if embedding_path.exists() and ref_audio_dir.exists():
            # Use reference audio from speaker directory (preferred method)
            audio_files = (list(ref_audio_dir.glob("*.wav")) +
                          list(ref_audio_dir.glob("*.mp3")) +
                          list(ref_audio_dir.glob("*.flac")))
            if audio_files:
                ref_audio = audio_files[0]
                if progress_bar:
                    progress_bar.progress(0.6, f"Synthesizing speech using {ref_audio.name}...")

                audio = tts_model.synthesize(normalized_text, speaker_wav=str(ref_audio))
            else:
                st.warning("No reference audio files found. Using default voice.")
                audio = tts_model.synthesize(normalized_text)
        else:
            st.warning("No speaker data found. Using default voice.")
            audio = tts_model.synthesize(normalized_text)

        if progress_bar:
            progress_bar.progress(0.8, "Processing audio...")

        # Handle multiple segments
        if len(text_segments) > 1 and audio is not None:
            all_audio = [audio]
            # Add silence between segments
            silence = np.zeros(int(0.3 * tts_model.output_sample_rate))
            for _ in range(len(text_segments) - 1):
                all_audio.append(silence)
            audio = np.concatenate(all_audio)

        if progress_bar:
            progress_bar.progress(1.0, "Synthesis completed!")

        return audio, tts_model.output_sample_rate

    except Exception as e:
        st.error(f"Error during synthesis: {str(e)}")
        return None

def main():
    # Create necessary directories
    create_directories()

    # Main header
    st.markdown('<h1 class="main-header">🤖 Conversational AI with Voice Cloning</h1>', unsafe_allow_html=True)
    st.markdown("**AI Agent that learns your voice and responds naturally** - Train the system with your voice samples and have conversations where the AI speaks in your voice.")

    # Ethics warning
    display_ethics_warning()
    
    # TTS Backend Warning
    if tts_caps['backend'] == 'pyttsx3':
        st.warning("⚠️ **Limited Functionality Mode**")
        st.info(f"**TTS Backend:** {tts_caps['description']}\n\n"
                "Voice cloning features are not available. You can still test the interface "
                "and generate basic speech using system TTS voices.")
    elif tts_caps['backend'] == 'coqui_tts':
        st.success(f"✅ **Full Functionality Available** - {tts_caps['description']}")
    else:
        st.error(f"❌ **TTS Not Available:** {tts_caps['description']}")
        st.stop()

    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Choose a function:", ["🏠 Home", "🎤 Train Speaker", "🔊 Synthesize Speech", "🤖 Conversational AI"])

    if page == "🏠 Home":
        st.header("Welcome to Conversational AI with Voice Cloning")

        st.markdown("""
        This web interface provides access to our conversational AI system that can learn your voice and respond naturally.

        ### How it works:
        1. **Train Speaker**: Upload audio samples to teach the AI your voice
        2. **Synthesize Speech**: Test voice cloning with custom text
        3. **Conversational AI**: Have natural conversations where the AI responds in your voice

        ### Features:
        - 🎭 **Emotional AI**: Detects and responds with appropriate emotions
        - 🎤 **Voice Cloning**: AI responses in your trained voice
        - 💬 **Natural Conversation**: Context-aware dialogue with memory
        - 🔄 **Real-time Interaction**: Back-and-forth conversation flow

        ### Requirements:
        - Clean audio samples (WAV/MP3 recommended)
        - At least 30 seconds of speech for voice training
        - Clear speaker with minimal background noise
        """)

        # Show available speakers
        st.subheader("Available Speakers")
        embeddings_dir = Path("outputs/embeddings")
        if embeddings_dir.exists():
            embeddings = list(embeddings_dir.glob("*.npy"))
            if embeddings:
                for emb_file in embeddings:
                    speaker_name = emb_file.stem
                    speaker_dir = Path("data/speakers") / speaker_name
                    num_files = len(list(speaker_dir.glob("*"))) if speaker_dir.exists() else 0
                    st.write(f"• **{speaker_name}** - {num_files} audio files")
            else:
                st.info("No trained speakers yet. Go to 'Train Speaker' to add one!")

    elif page == "🎤 Train Speaker":
        st.header("Train Speaker Voice")

        if not tts_caps['voice_cloning']:
            st.error("❌ **Voice Cloning Not Available**")
            st.warning("Speaker training requires Coqui TTS (XTTS v2) which is not compatible with Python 3.13. "
                      "Currently using pyttsx3 fallback which doesn't support voice cloning.")
            st.info("To enable voice cloning, please use Python 3.11 and install Coqui TTS.")
            return

        st.markdown("""
        Upload audio samples from a speaker to create their voice profile.
        The system will learn the speaker's characteristics and create an embedding.
        """)

        with st.form("train_speaker_form"):
            speaker_name = st.text_input("Speaker Name", placeholder="e.g., john_doe")

            uploaded_files = st.file_uploader(
                "Upload Audio Files",
                type=["wav", "mp3", "flac", "m4a"],
                accept_multiple_files=True,
                help="Upload 30s-5min of clean speech. WAV/MP3 recommended."
            )

            consent_checkbox = st.checkbox("I confirm I have obtained proper consent from the speaker")

            submitted = st.form_submit_button("Train Speaker Voice")

            if submitted:
                if not speaker_name:
                    st.error("Please enter a speaker name.")
                elif not uploaded_files:
                    st.error("Please upload at least one audio file.")
                elif not consent_checkbox:
                    st.error("Please confirm you have obtained proper consent.")
                else:
                    # Save uploaded files
                    with st.spinner("Saving audio files..."):
                        saved_files = save_uploaded_files(uploaded_files, speaker_name)
                        st.success(f"Saved {len(saved_files)} audio files for speaker '{speaker_name}'")

                    # Train speaker embedding
                    progress_bar = st.progress(0, "Starting training...")
                    result = train_speaker_embedding(speaker_name, progress_bar)

                    if result:
                        st.success("✅ Speaker training completed!")
                        st.json({
                            "Speaker": speaker_name,
                            "Audio Files": result["num_files"],
                            "Total Duration": ".1f",
                            "Embedding Shape": str(result["embedding_shape"]),
                            "Embedding Saved": str(result["embedding_path"])
                        })

                        st.balloons()
                    else:
                        st.error("Training failed. Please check the audio files and try again.")

    elif page == "🔊 Synthesize Speech":
        st.header("Synthesize Speech")

        if tts_caps['voice_cloning']:
            st.markdown("""
            Generate speech in a trained speaker's voice using any text input.
            """)

            # Get available speakers
            embeddings_dir = Path("outputs/embeddings")
            available_speakers = []
            if embeddings_dir.exists():
                available_speakers = [f.stem for f in embeddings_dir.glob("*.npy")]

            if not available_speakers:
                st.warning("No trained speakers available. Please train a speaker first.")
                st.info("Go to the 'Train Speaker' page to add speakers.")
                return
        else:
            st.markdown("""
            Generate basic speech using system TTS voices.
            **Note:** Voice cloning is not available with the current TTS backend.
            """)
            available_speakers = ["System Default"]
            selected_speaker = "System Default"
        
        with st.form("synthesize_form"):
            if tts_caps['voice_cloning']:
                col1, col2 = st.columns(2)

                with col1:
                    selected_speaker = st.selectbox("Select Speaker", available_speakers)

                with col2:
                    model_options = {
                        "Tacotron2 (Default)": "tts_models/en/ljspeech/tacotron2-DDC",
                        "VITS": "tts_models/en/vctk/vits",
                        "Glow-TTS": "tts_models/en/ljspeech/glow-tts"
                    }
                    selected_model = st.selectbox("TTS Model", list(model_options.keys()))
            else:
                selected_speaker = "System Default"
                model_options = {"System TTS": "pyttsx3"}
                selected_model = "System TTS"
                st.info("Using system TTS engine (pyttsx3)")

            text_input = st.text_area(
                "Text to Synthesize",
                placeholder="Enter the text you want to convert to speech...",
                height=100
            )

            synthesize_button = st.form_submit_button("🎵 Generate Speech")

        # Display results outside the form
        if 'audio_data' in st.session_state and 'sample_rate' in st.session_state and 'selected_speaker' in st.session_state:
            audio_data = st.session_state.audio_data
            sample_rate = st.session_state.sample_rate
            selected_speaker = st.session_state.selected_speaker
            
            st.success("✅ Speech synthesis completed!")

            # Display audio player
            st.audio(st.session_state.audio_path, format="audio/wav")

            # Download button (outside form)
            with open(st.session_state.audio_path, "rb") as f:
                st.download_button(
                    label="📥 Download Audio",
                    data=f,
                    file_name=f"{selected_speaker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav",
                    mime="audio/wav"
                )

            # Show details
            duration = len(audio_data) / sample_rate
            st.info(".2f")

            # Cleanup button
            if st.button("🗑️ Clear Results"):
                if os.path.exists(st.session_state.audio_path):
                    os.unlink(st.session_state.audio_path)
                del st.session_state.audio_data
                del st.session_state.sample_rate
                del st.session_state.selected_speaker
                del st.session_state.audio_path
                st.rerun()

        if synthesize_button:
            if not text_input.strip():
                st.error("Please enter some text to synthesize.")
            else:
                progress_bar = st.progress(0, "Starting synthesis...")
                audio_data, sample_rate = synthesize_speech(
                    text_input,
                    selected_speaker if tts_caps['voice_cloning'] else None,
                    model_options[selected_model] if tts_caps['voice_cloning'] else None,
                    progress_bar
                )

                if audio_data is not None:
                    # Save temporary audio file for playback/download
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                        temp_path = temp_file.name
                        save_audio(audio_data, temp_path, sample_rate=sample_rate)

                    # Store in session state
                    st.session_state.audio_data = audio_data
                    st.session_state.sample_rate = sample_rate
                    st.session_state.selected_speaker = selected_speaker
                    st.session_state.audio_path = temp_path
                    
                    st.rerun()  # Refresh to show results

    elif page == "🤖 Conversational AI":
        st.header("Conversational AI with Your Voice")

        if not CONVERSATIONAL_AI_AVAILABLE:
            st.error("❌ **Conversational AI Not Available**")
            st.warning("The conversational AI system requires additional dependencies. Please check the installation.")
            return

        if not tts_caps['voice_cloning']:
            st.warning("⚠️ **Limited Voice Cloning**")
            st.info("For best results, use a trained speaker voice. Currently using system TTS fallback.")

        st.markdown("""
        Have a natural conversation with an AI that responds in your voice!

        ### How it works:
        1. **Select Your Voice**: Choose a trained speaker (or use system default)
        2. **Record or Type**: Speak naturally or type your message
        3. **AI Responds**: Get contextual responses with emotion
        4. **Hear Your Voice**: Responses are synthesized in your voice

        ### Features:
        - 🎭 **Emotional Responses**: AI detects and responds with appropriate emotions
        - 🎤 **Voice Cloning**: Responses in your trained voice
        - 💬 **Context Awareness**: Maintains conversation history
        - 🔄 **Real-time Interaction**: Natural back-and-forth dialogue
        """)

        # Get available speakers
        embeddings_dir = Path("outputs/embeddings")
        available_speakers = []
        if embeddings_dir.exists():
            available_speakers = [f.stem for f in embeddings_dir.glob("*.npy")]

        if not available_speakers and tts_caps['voice_cloning']:
            st.warning("No trained speakers available. The AI will use default voices.")
            st.info("Go to 'Train Speaker' to add your voice for personalized responses.")
            available_speakers = ["Default Voice"]

        # Speaker selection
        if available_speakers:
            selected_speaker = st.selectbox("Select Your Voice", available_speakers)
        else:
            selected_speaker = "System Default"
            st.info("Using system default voice (voice cloning not available)")

        # Initialize conversational AI in session state
        if 'conversational_ai' not in st.session_state:
            try:
                with st.spinner("Initializing Conversational AI..."):
                    st.session_state.conversational_ai = ConversationalAI()
                st.success("✅ AI initialized and ready for conversation!")
            except Exception as e:
                st.error(f"Failed to initialize Conversational AI: {e}")
                return

        # Conversation history
        if 'conversation_history' not in st.session_state:
            st.session_state.conversation_history = []

        # Display conversation history
        st.subheader("💬 Conversation")

        # Create containers for conversation
        conversation_container = st.container()

        with conversation_container:
            if not st.session_state.conversation_history:
                st.info("👋 Start a conversation! Type a message or record your voice below.")
            else:
                for i, (role, message, emotion, audio_path) in enumerate(st.session_state.conversation_history):
                    if role == "user":
                        with st.chat_message("user"):
                            st.write(f"🗣️ **You:** {message}")
                    else:  # assistant
                        with st.chat_message("assistant"):
                            st.write(f"🤖 **AI** ({emotion}): {message}")
                            if audio_path and os.path.exists(audio_path):
                                st.audio(audio_path, format="audio/wav")

        # Input section
        st.subheader("Your Turn")

        # Text input option
        text_input = st.text_input("Type your message:", key="text_input")

        # Audio recording option (placeholder - would need additional setup)
        st.info("🎤 **Voice Input**: Audio recording requires additional browser permissions. For now, please type your messages.")

        # Send button
        if st.button("Send Message", type="primary"):
            if not text_input.strip():
                st.error("Please enter a message.")
            else:
                # Add user message to history
                st.session_state.conversation_history.append(("user", text_input.strip(), None, None))

                # Process through conversational AI
                with st.spinner("AI is thinking..."):
                    try:
                        # Process text input (skip ASR)
                        response_text, response_audio, detected_emotion, prosody_params = \
                            st.session_state.conversational_ai.process_text_input(text_input.strip())

                        # Save audio response
                        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                            audio_path = temp_file.name
                            save_audio(response_audio, audio_path, sample_rate=22050)

                        # Add AI response to history
                        st.session_state.conversation_history.append(("assistant", response_text, detected_emotion, audio_path))

                        st.success(f"AI responded with emotion: **{detected_emotion}**")
                        st.rerun()

                    except Exception as e:
                        st.error(f"Error processing conversation: {e}")

        # Clear conversation button
        if st.button("🗑️ Clear Conversation"):
            # Clean up audio files
            for _, _, _, audio_path in st.session_state.conversation_history:
                if audio_path and os.path.exists(audio_path):
                    try:
                        os.unlink(audio_path)
                    except:
                        pass

            st.session_state.conversation_history = []
            st.success("Conversation cleared!")
            st.rerun()

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
    <p>Conversational AI with Voice Cloning - Educational & Research Use Only</p>
    <p>⚠️ Always label AI-generated speech appropriately</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()