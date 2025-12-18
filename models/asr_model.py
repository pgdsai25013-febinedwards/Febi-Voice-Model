"""
Automatic Speech Recognition (ASR) Module

Converts speech audio to text transcriptions.
This is Stage 1 of the conversational AI pipeline.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Optional, Union, List
import logging

logger = logging.getLogger(__name__)


class ASRModel:
    """
    Speech-to-Text model using pre-trained ASR.
    
    Converts audio waveforms to text transcriptions.
    Supports multiple ASR backends:
    - Whisper (OpenAI) - state-of-the-art, multilingual
    - SpeechBrain - lightweight, fast
    - Wav2Vec2 - Facebook's ASR model
    
    Attributes:
        model: Pre-trained ASR model
        device: Computation device (CPU or GPU)
        sample_rate: Expected audio sample rate
    """
    
    def __init__(self, model_type: str = "whisper", model_size: str = "base",
                 device: Optional[str] = None, language: str = "en"):
        """
        Initialize ASR model.
        
        Args:
            model_type: Type of ASR model ("whisper", "speechbrain", "wav2vec2")
            model_size: Model size variant (e.g., "tiny", "base", "small" for Whisper)
            device: Device to run on ('cpu', 'cuda', or None for auto-detection)
            language: Language code (default: "en")
        """
        # Auto-detect device if not specified
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.device = device
        self.model_type = model_type
        self.model_size = model_size
        self.language = language
        self.sample_rate = 16000  # Standard ASR sample rate
        
        logger.info(f"Initializing ASR Model ({model_type}, {model_size}) on device: {device}")
        
        try:
            if model_type == "whisper":
                self._init_whisper(model_size, language)
            elif model_type == "speechbrain":
                self._init_speechbrain()
            elif model_type == "wav2vec2":
                self._init_wav2vec2()
            else:
                raise ValueError(f"Unsupported ASR model type: {model_type}")
                
            logger.info(f"ASR Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load ASR model: {e}")
            raise
    
    def _init_whisper(self, model_size: str, language: str):
        """Initialize OpenAI Whisper model."""
        try:
            import whisper
            self.model = whisper.load_model(model_size, device=self.device)
            self.language = language
            logger.info(f"Whisper {model_size} loaded successfully")
        except ImportError:
            logger.warning("Whisper not available, falling back to speechbrain")
            self._init_speechbrain()
    
    def _init_speechbrain(self):
        """Initialize SpeechBrain ASR model."""
        try:
            from speechbrain.inference.ASR import EncoderDecoderASR
            self.model = EncoderDecoderASR.from_hparams(
                source="speechbrain/asr-crdnn-commonvoice-en",
                savedir="pretrained_models/asr_speechbrain",
                run_opts={"device": self.device}
            )
            self.sample_rate = 16000
            logger.info("SpeechBrain ASR loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load SpeechBrain ASR: {e}")
            raise
    
    def _init_wav2vec2(self):
        """Initialize Wav2Vec2 ASR model."""
        try:
            from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
            processor_name = "facebook/wav2vec2-base-960h"
            self.processor = Wav2Vec2Processor.from_pretrained(processor_name)
            self.model = Wav2Vec2ForCTC.from_pretrained(processor_name)
            self.model.to(self.device)
            self.model.eval()
            self.sample_rate = 16000
            logger.info("Wav2Vec2 ASR loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Wav2Vec2: {e}")
            raise
    
    @torch.no_grad()
    def transcribe(self, audio: np.ndarray, sample_rate: int = None) -> str:
        """
        Transcribe audio to text.
        
        Args:
            audio: Audio waveform (1D numpy array, normalized to [-1, 1])
            sample_rate: Sample rate of audio (will be resampled if needed)
        
        Returns:
            Transcribed text string
        """
        if sample_rate is None:
            sample_rate = self.sample_rate
        
        # Resample if necessary
        if sample_rate != self.sample_rate:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=self.sample_rate)
        
        try:
            if self.model_type == "whisper":
                # Whisper expects float32 audio in range [-1, 1]
                result = self.model.transcribe(audio, language=self.language)
                text = result["text"].strip()
                
            elif self.model_type == "speechbrain":
                # SpeechBrain expects tensor input
                audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).to(self.device)
                text = self.model.transcribe_batch(audio_tensor)[0]
                
            elif self.model_type == "wav2vec2":
                # Wav2Vec2 processing
                inputs = self.processor(audio, sampling_rate=self.sample_rate, 
                                       return_tensors="pt", padding=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    logits = self.model(**inputs).logits
                
                predicted_ids = torch.argmax(logits, dim=-1)
                text = self.processor.decode(predicted_ids[0])
            
            logger.debug(f"Transcribed: {text[:100]}..." if len(text) > 100 else f"Transcribed: {text}")
            return text.strip()
            
        except Exception as e:
            logger.error(f"Error during transcription: {e}")
            raise
    
    @torch.no_grad()
    def transcribe_file(self, audio_path: Union[str, Path]) -> str:
        """
        Transcribe audio file to text.
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Transcribed text string
        """
        import librosa
        audio, sr = librosa.load(str(audio_path), sr=None)
        return self.transcribe(audio, sample_rate=sr)
    
    @property
    def input_sample_rate(self) -> int:
        """Get expected input sample rate."""
        return self.sample_rate

