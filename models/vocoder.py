"""
Neural Vocoder Module

Converts mel-spectrograms to audio waveforms using a pre-trained HiFi-GAN vocoder.
HiFi-GAN is a Generative Adversarial Network that generates high-quality audio
from mel-spectrograms.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Optional, Union
import logging
from TTS.vocoder.utils.generic_utils import setup_generator

logger = logging.getLogger(__name__)


class NeuralVocoder:
    """
    Neural vocoder using HiFi-GAN architecture.
    
    HiFi-GAN (High-Fidelity Generative Adversarial Networks) uses:
    - Multi-period discriminator for multi-scale audio generation
    - Multi-receptive field fusion for better waveform generation
    - Adversarial training for high-quality audio
    
    The vocoder takes mel-spectrograms (time-frequency representations) and
    generates corresponding audio waveforms.
    
    Attributes:
        model: Pre-trained HiFi-GAN generator
        device: Computation device (CPU or GPU)
        sample_rate: Output audio sample rate
    """
    
    def __init__(self, device: Optional[str] = None, model_name: str = "hifigan_v2"):
        """
        Initialize HiFi-GAN vocoder.
        
        Args:
            device: Device to run on ('cpu', 'cuda', or None for auto-detection)
            model_name: Vocoder model name (hifigan_v2, hifigan_v1, etc.)
        """
        # Auto-detect device if not specified
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.device = device
        self.model_name = model_name
        logger.info(f"Initializing Neural Vocoder (HiFi-GAN) on device: {device}")
        
        # Load pre-trained HiFi-GAN model from Coqui TTS
        try:
            # HiFi-GAN vocoder configuration
            # Using universal vocoder that works with 22050 Hz sample rate
            vocoder_config = {
                "model_path": None,  # Will download automatically
                "config_path": None,
                "model_name": model_name
            }
            
            # Setup generator (vocoder model)
            self.model = setup_generator(vocoder_config)
            self.model.to(device)
            self.model.eval()  # Set to evaluation mode
            
            # HiFi-GAN typically outputs at 22050 Hz
            self.sample_rate = 22050
            
            logger.info(f"Neural Vocoder loaded successfully (sample_rate: {self.sample_rate} Hz)")
        except Exception as e:
            logger.error(f"Failed to load vocoder: {e}")
            # Fallback: try using TTS API directly
            try:
                from TTS.api import TTS
                logger.info("Attempting alternative vocoder loading...")
                # This will be handled differently in the TTS model
                self.model = None
                self.use_tts_vocoder = True
            except:
                raise RuntimeError(f"Could not load vocoder: {e}")
    
    @torch.no_grad()
    def vocode(self, mel_spectrogram: np.ndarray) -> np.ndarray:
        """
        Convert mel-spectrogram to audio waveform.
        
        The vocoder generates audio by:
        1. Upsampling mel-spectrogram frames to audio samples
        2. Learning fine-grained waveform details through GAN training
        3. Producing high-quality audio with natural timbre
        
        Args:
            mel_spectrogram: Mel-spectrogram (frames, n_mels) or (batch, frames, n_mels)
        
        Returns:
            Audio waveform as numpy array (normalized to [-1, 1])
        """
        if self.model is None:
            raise RuntimeError("Vocoder model not loaded")
        
        # Convert to tensor
        if isinstance(mel_spectrogram, np.ndarray):
            mel_tensor = torch.from_numpy(mel_spectrogram).float()
        else:
            mel_tensor = mel_spectrogram.float()
        
        # Add batch dimension if needed
        if mel_tensor.dim() == 2:
            mel_tensor = mel_tensor.unsqueeze(0)
        
        # Move to device
        mel_tensor = mel_tensor.to(self.device)
        
        # Generate waveform
        # HiFi-GAN generator outputs audio directly
        try:
            waveform = self.model(mel_tensor)
            
            # Remove batch dimension and convert to numpy
            if waveform.dim() > 1:
                waveform = waveform.squeeze(0)
            
            waveform = waveform.cpu().numpy()
            
            # If stereo, take first channel
            if waveform.ndim > 1:
                waveform = waveform[0] if waveform.shape[0] < waveform.shape[1] else waveform[:, 0]
            
            # Normalize to [-1, 1] range
            max_val = np.abs(waveform).max()
            if max_val > 0:
                waveform = waveform / max_val * 0.95  # Slight headroom
            
            logger.debug(f"Generated waveform: shape={waveform.shape}, duration={len(waveform)/self.sample_rate:.2f}s")
            
            return waveform
            
        except Exception as e:
            logger.error(f"Error during vocoding: {e}")
            raise
    
    @property
    def output_sample_rate(self) -> int:
        """Get output audio sample rate."""
        return self.sample_rate

