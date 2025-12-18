"""
Text-to-Speech Acoustic Model Module

Converts text to mel-spectrograms conditioned on speaker embeddings.
Uses pre-trained Tacotron2 or VITS models that can be conditioned on
speaker identity for voice cloning.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Optional, Union, Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class TTSModel:
    """
    Text-to-Speech model that generates mel-spectrograms from text.
    
    Supports multiple TTS architectures:
    - Tacotron2: Attention-based seq2seq model
    - VITS: End-to-end TTS with variational inference
    
    The model conditions on speaker embeddings to generate speech in
    the target speaker's voice.
    
    Attributes:
        model: Pre-trained TTS model
        vocoder: Integrated vocoder (if model includes it)
        device: Computation device (CPU or GPU)
        sample_rate: Audio sample rate
    """
    
    def __init__(self, model_name: str = "tts_models/en/ljspeech/tacotron2-DDC",
                 device: Optional[str] = None, use_cuda: bool = True):
        """
        Initialize TTS model.
        
        Args:
            model_name: Name of pre-trained TTS model from Coqui TTS
                       Options:
                       - "tts_models/en/ljspeech/tacotron2-DDC" (Tacotron2)
                       - "tts_models/en/ljspeech/tacotron2-DCA" (Tacotron2 with attention)
                       - "tts_models/en/vctk/vits" (VITS, multi-speaker)
            device: Device to run on
            use_cuda: Whether to use GPU if available
        """
        # Auto-detect device
        if device is None:
            device = 'cuda' if (use_cuda and torch.cuda.is_available()) else 'cpu'
        
        self.device = device
        self.model_name = model_name
        logger.info(f"Initializing TTS Model ({model_name}) on device: {device}")
        
        # Try to use Coqui TTS first, fallback to pyttsx3
        self.use_coqui = False
        self.use_pyttsx3 = False
        
        try:
            from TTS.api import TTS
            
            # Initialize TTS model
            # TTS API handles model loading, vocoder integration, etc.
            self.tts = TTS(model_name=model_name, progress_bar=False)
            
            # Move to device
            if hasattr(self.tts, 'to'):
                self.tts.to(device)
            
            # Get sample rate from model
            self.sample_rate = 22050  # Default for most TTS models
            
            self.use_coqui = True
            logger.info(f"Coqui TTS Model loaded successfully (sample_rate: {self.sample_rate} Hz)")
            
        except ImportError as e:
            logger.warning(f"Coqui TTS not available: {e}")
            logger.info("Falling back to pyttsx3 for demonstration purposes")
            
            try:
                import pyttsx3
                self.engine = pyttsx3.init()
                self.sample_rate = 22050  # pyttsx3 default
                self.use_pyttsx3 = True
                logger.info("pyttsx3 TTS initialized successfully")
                
                # Configure voice (try to use a female voice if available)
                voices = self.engine.getProperty('voices')
                if voices:
                    # Try to find a female voice
                    for voice in voices:
                        if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                            self.engine.setProperty('voice', voice.id)
                            break
                
            except ImportError as e:
                logger.error(f"pyttsx3 also not available: {e}")
                raise RuntimeError("No TTS backend available. Please install TTS or pyttsx3.")
        except Exception as e:
            logger.error(f"Failed to load TTS model: {e}")
            raise
    
    @torch.no_grad()
    def synthesize(self, text: str, speaker_wav: Optional[Union[str, Path]] = None,
                   speaker_embedding: Optional[np.ndarray] = None,
                   language: str = "en",
                   emotion: Optional[str] = None,
                   prosody_params: Optional[Dict] = None) -> np.ndarray:
        """
        Synthesize speech from text with optional emotion/prosody conditioning.
        
        The synthesis process:
        1. Text normalization and tokenization
        2. Text encoder converts tokens to hidden states
        3. Decoder generates mel-spectrogram frames (conditioned on speaker embedding + prosody)
        4. Vocoder converts mel-spectrogram to waveform
        
        Args:
            text: Input text to synthesize
            speaker_wav: Path to reference audio for voice cloning (alternative to embedding)
            speaker_embedding: Pre-computed speaker embedding vector
            language: Language code (default: "en")
            emotion: Emotion label for prosody conditioning (e.g., "happy", "sad")
            prosody_params: Dictionary with prosody parameters (pitch_shift, energy_scale, speed_factor)
        
        Returns:
            Audio waveform as numpy array
        """
        try:
            if self.use_coqui:
                # Use Coqui TTS API for synthesis
                # The API handles text processing, TTS generation, and vocoding
                
                # Method 1: Use speaker_wav (TTS will extract embedding internally)
                if speaker_wav is not None:
                    speaker_wav = str(speaker_wav)
                    logger.info(f"Synthesizing with reference audio: {speaker_wav}")
                    
                    # Generate audio using reference speaker
                    # TTS API handles embedding extraction internally
                    output_path = "temp_output.wav"
                    self.tts.tts_to_file(
                        text=text,
                        file_path=output_path,
                        speaker_wav=speaker_wav,
                        language=language
                    )
                    
                    # Load generated audio
                    import soundfile as sf
                    audio, sr = sf.read(output_path)
                    
                    # Clean up temp file
                    Path(output_path).unlink(missing_ok=True)
                    
                    return audio.astype(np.float32)
                
                # Method 2: Use pre-computed speaker embedding
                # Note: Coqui TTS API doesn't directly support passing embeddings
                # So we'll use a workaround with a temporary reference file
                elif speaker_embedding is not None:
                    logger.warning("Direct embedding input not fully supported, using fallback method")
                    # For now, we'll need to save embedding to a reference file
                    # This is a limitation - in production, you'd modify the TTS API
                    raise NotImplementedError(
                        "Direct embedding input requires custom TTS model implementation. "
                        "Use speaker_wav parameter instead."
                    )
                
                # Method 3: Default synthesis (no voice cloning)
                else:
                    logger.info("Synthesizing without speaker conditioning")
                    
                    # Apply prosody modifications if provided
                    if prosody_params is not None:
                        # Note: Coqui TTS API has limited prosody control
                        # For full prosody control, would need custom TTS implementation
                        logger.debug(f"Prosody params provided but limited support in API: {prosody_params}")
                    
                    output_path = "temp_output.wav"
                    self.tts.tts_to_file(
                        text=text,
                        file_path=output_path,
                        language=language
                    )
                    
                    import soundfile as sf
                    audio, sr = sf.read(output_path)
                    Path(output_path).unlink(missing_ok=True)
                    
                    # Apply prosody post-processing if needed
                    if prosody_params is not None:
                        audio = self._apply_prosody_post_processing(audio, prosody_params, sr)
                    
                    return audio.astype(np.float32)
            
            elif self.use_pyttsx3:
                # Use pyttsx3 for synthesis (fallback mode)
                logger.info("Using pyttsx3 for synthesis (demonstration mode)")
                
                # pyttsx3 works with system TTS engines
                # Note: Voice cloning won't work with pyttsx3, but we can demonstrate the interface
                
                import tempfile
                import soundfile as sf
                
                # Set speech rate and volume
                self.engine.setProperty('rate', 180)  # Speed of speech
                self.engine.setProperty('volume', 0.9)  # Volume level (0.0 to 1.0)
                
                # Save to temporary file
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                    temp_path = temp_file.name
                
                # Synthesize speech
                self.engine.save_to_file(text, temp_path)
                self.engine.runAndWait()
                
                # Load the generated audio
                audio, sr = sf.read(temp_path)
                
                # Clean up
                Path(temp_path).unlink(missing_ok=True)
                
                # Convert to float32 and ensure proper format
                audio = audio.astype(np.float32)
                
                # Normalize audio to [-1, 1] range if needed
                if audio.max() > 1.0 or audio.min() < -1.0:
                    audio = audio / max(abs(audio.max()), abs(audio.min()))
                
                logger.info(f"Generated audio with pyttsx3: {len(audio)} samples at {sr} Hz")
                
                # Apply prosody modifications if provided
                if prosody_params is not None:
                    audio = self._apply_prosody_post_processing(audio, prosody_params, sr)
                
                return audio
            
            else:
                raise RuntimeError("No TTS backend available")
                
        except Exception as e:
            logger.error(f"Error during synthesis: {e}")
            raise
    
    @torch.no_grad()
    def text_to_mel(self, text: str, speaker_embedding: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Convert text to mel-spectrogram (without vocoding).
        
        This is useful if you want to use a separate vocoder or process
        the mel-spectrogram before converting to audio.
        
        Args:
            text: Input text
            speaker_embedding: Optional speaker embedding for conditioning
        
        Returns:
            Mel-spectrogram as numpy array (frames, n_mels)
        """
        # Note: Coqui TTS API doesn't expose mel-spectrogram output directly
        # This would require accessing internal model components
        logger.warning("text_to_mel requires direct model access - using full synthesis pipeline")
        
        # For now, synthesize full audio
        # In a custom implementation, you'd extract mel from the model
        raise NotImplementedError(
            "Mel-spectrogram extraction requires custom TTS model implementation. "
            "Use synthesize() for end-to-end generation."
        )
    
    def set_speaker(self, speaker_wav: Union[str, Path]):
        """
        Set reference speaker for voice cloning.
        
        Args:
            speaker_wav: Path to reference audio file
        """
        self.reference_speaker = str(speaker_wav)
        logger.info(f"Set reference speaker: {speaker_wav}")
    
    def _apply_prosody_post_processing(self, audio: np.ndarray, 
                                       prosody_params: Dict, 
                                       sample_rate: int) -> np.ndarray:
        """
        Apply prosody modifications to audio (post-processing).
        
        This is a simplified approach. Full prosody control would require
        model-level conditioning, but we can apply some audio effects here.
        
        Args:
            audio: Audio waveform
            prosody_params: Dictionary with prosody parameters
            sample_rate: Audio sample rate
        
        Returns:
            Modified audio waveform
        """
        import librosa
        
        modified_audio = audio.copy()
        
        # Apply speed modification (time stretching)
        if 'speed_factor' in prosody_params:
            speed_factor = prosody_params['speed_factor']
            if speed_factor != 1.0:
                modified_audio = librosa.effects.time_stretch(modified_audio, rate=speed_factor)
        
        # Apply energy scaling (volume)
        if 'energy_scale' in prosody_params:
            energy_scale = prosody_params['energy_scale']
            modified_audio = modified_audio * energy_scale
            modified_audio = np.clip(modified_audio, -1.0, 1.0)
        
        # Note: Pitch shifting requires more complex processing
        # For now, we'll leave pitch as-is (full pitch control needs vocoder-level changes)
        if 'pitch_shift' in prosody_params:
            pitch_shift = prosody_params['pitch_shift']
            if abs(pitch_shift) > 0.01:  # Only if significant shift
                # Simple pitch shift using librosa (limited quality)
                # n_steps is in semitones
                n_steps = pitch_shift * 12  # Convert to semitones
                modified_audio = librosa.effects.pitch_shift(
                    modified_audio, 
                    sr=sample_rate, 
                    n_steps=n_steps
                )
        
        logger.debug(f"Applied prosody post-processing: {prosody_params}")
        return modified_audio
    
    @property
    def output_sample_rate(self) -> int:
        """Get output audio sample rate."""
        return self.sample_rate

