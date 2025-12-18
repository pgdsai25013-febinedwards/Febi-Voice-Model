"""
Audio preprocessing utilities for voice cloning.

This module handles:
- Audio resampling
- Silence trimming
- Normalization
- Format conversion
"""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from typing import List, Union, Tuple
import logging

logger = logging.getLogger(__name__)

# Target sample rate for all models
TARGET_SAMPLE_RATE = 22050

# Audio normalization parameters
NORMALIZATION_TARGET = 0.95  # Peak normalization target


def load_audio(file_path: Union[str, Path], sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """
    Load audio file and resample to target sample rate.
    
    Args:
        file_path: Path to audio file
        sample_rate: Target sample rate (default: 22050 Hz)
    
    Returns:
        Audio waveform as numpy array (normalized to [-1, 1])
    """
    try:
        # Load audio file
        audio, sr = librosa.load(str(file_path), sr=sample_rate, mono=True)
        
        logger.info(f"Loaded audio: {file_path}, duration: {len(audio)/sr:.2f}s, sample_rate: {sr}")
        
        return audio
    except Exception as e:
        logger.error(f"Error loading audio {file_path}: {e}")
        raise


def trim_silence(audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE, 
                 frame_length: int = 2048, hop_length: int = 512,
                 top_db: int = 30) -> np.ndarray:
    """
    Trim silence from the beginning and end of audio.
    
    Uses librosa's VAD (Voice Activity Detection) to detect non-silent regions.
    
    Args:
        audio: Audio waveform
        sample_rate: Sample rate of audio
        frame_length: FFT window size for spectral analysis
        hop_length: Number of samples between frames
        top_db: Silence threshold in dB (higher = more aggressive trimming)
    
    Returns:
        Trimmed audio waveform
    """
    # Trim silence from both ends
    trimmed, _ = librosa.effects.trim(
        audio,
        top_db=top_db,
        frame_length=frame_length,
        hop_length=hop_length
    )
    
    original_length = len(audio) / sample_rate
    trimmed_length = len(trimmed) / sample_rate
    
    if original_length > trimmed_length:
        logger.info(f"Trimmed silence: {original_length:.2f}s -> {trimmed_length:.2f}s")
    
    return trimmed


def normalize_audio(audio: np.ndarray, target: float = NORMALIZATION_TARGET) -> np.ndarray:
    """
    Normalize audio to target peak amplitude.
    
    Args:
        audio: Audio waveform
        target: Target peak amplitude (default: 0.95)
    
    Returns:
        Normalized audio waveform
    """
    # Avoid division by zero
    max_val = np.abs(audio).max()
    if max_val > 0:
        # Normalize to target peak
        normalized = audio * (target / max_val)
        # Clip to prevent any values outside [-1, 1]
        normalized = np.clip(normalized, -1.0, 1.0)
        return normalized
    return audio


def preprocess_audio(file_path: Union[str, Path], 
                     trim: bool = True,
                     normalize: bool = True) -> np.ndarray:
    """
    Complete audio preprocessing pipeline.
    
    Args:
        file_path: Path to audio file
        trim: Whether to trim silence
        normalize: Whether to normalize amplitude
    
    Returns:
        Preprocessed audio waveform
    """
    # Load and resample
    audio = load_audio(file_path)
    
    # Trim silence
    if trim:
        audio = trim_silence(audio)
    
    # Normalize
    if normalize:
        audio = normalize_audio(audio)
    
    return audio


def process_audio_directory(directory: Union[str, Path]) -> List[np.ndarray]:
    """
    Process all audio files in a directory.
    
    Supports: .wav, .mp3, .flac, .ogg
    
    Args:
        directory: Path to directory containing audio files
    
    Returns:
        List of preprocessed audio waveforms
    """
    directory = Path(directory)
    audio_files = []
    
    # Supported extensions
    extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
    
    for ext in extensions:
        audio_files.extend(directory.glob(f'*{ext}'))
        audio_files.extend(directory.glob(f'*{ext.upper()}'))
    
    if not audio_files:
        raise ValueError(f"No audio files found in {directory}")
    
    logger.info(f"Found {len(audio_files)} audio files in {directory}")
    
    # Process all files
    processed_audio = []
    for audio_file in sorted(audio_files):
        try:
            audio = preprocess_audio(audio_file)
            processed_audio.append(audio)
        except Exception as e:
            logger.warning(f"Failed to process {audio_file}: {e}")
    
    if not processed_audio:
        raise ValueError(f"No audio files could be processed from {directory}")
    
    total_duration = sum(len(a) for a in processed_audio) / TARGET_SAMPLE_RATE
    logger.info(f"Total audio duration: {total_duration:.2f}s")
    
    return processed_audio


def save_audio(audio: np.ndarray, output_path: Union[str, Path], 
               sample_rate: int = TARGET_SAMPLE_RATE):
    """
    Save audio waveform to file.
    
    Args:
        audio: Audio waveform (normalized to [-1, 1])
        output_path: Output file path
        sample_rate: Sample rate to save at
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    sf.write(str(output_path), audio, sample_rate)
    logger.info(f"Saved audio to {output_path}")


def get_audio_info(file_path: Union[str, Path]) -> dict:
    """
    Get information about an audio file.
    
    Args:
        file_path: Path to audio file
    
    Returns:
        Dictionary with audio information
    """
    info = sf.info(str(file_path))
    duration = info.duration
    
    return {
        'duration': duration,
        'sample_rate': info.samplerate,
        'channels': info.channels,
        'format': info.format,
        'subtype': info.subtype
    }

