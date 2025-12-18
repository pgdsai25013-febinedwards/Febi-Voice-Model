"""
Speaker Encoder Module

Extracts speaker embeddings from audio samples using a pre-trained ECAPA-TDNN model.
The encoder learns to map variable-length audio to fixed-dimensional embeddings
that capture speaker identity characteristics.
"""

import torch
import torchaudio
import numpy as np
from pathlib import Path
from typing import List, Union, Optional
import logging
from speechbrain.inference.speaker import EncoderClassifier

logger = logging.getLogger(__name__)


class SpeakerEncoder:
    """
    Speaker embedding extractor using ECAPA-TDNN model from SpeechBrain.
    
    ECAPA-TDNN (Emphasized Channel Attention, Propagation and Aggregation)
    is a state-of-the-art speaker verification model that uses:
    - Time Delay Neural Networks (TDNN)
    - Squeeze-and-Excitation blocks for channel attention
    - Attentive Statistical Pooling
    
    Attributes:
        model: Pre-trained encoder classifier
        device: Computation device (CPU or GPU)
        embedding_dim: Dimension of speaker embeddings
    """
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialize speaker encoder with pre-trained ECAPA-TDNN model.
        
        Args:
            device: Device to run on ('cpu', 'cuda', or None for auto-detection)
        """
        # Auto-detect device if not specified
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.device = device
        logger.info(f"Initializing Speaker Encoder on device: {device}")
        
        # Load pre-trained ECAPA-TDNN model from SpeechBrain
        # This model was trained on VoxCeleb dataset
        try:
            self.model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                run_opts={"device": device},
                savedir="pretrained_models/speaker_encoder"
            )
            self.embedding_dim = 192  # ECAPA-TDNN output dimension
            logger.info(f"Speaker Encoder loaded successfully (embedding dim: {self.embedding_dim})")
        except Exception as e:
            logger.error(f"Failed to load speaker encoder: {e}")
            raise
    
    @torch.no_grad()
    def encode(self, audio: np.ndarray, sample_rate: int = 22050) -> np.ndarray:
        """
        Extract speaker embedding from audio waveform.
        
        The embedding captures speaker characteristics like:
        - Vocal tract shape (timbre)
        - Pitch patterns
        - Speaking style
        - Accent characteristics
        
        Args:
            audio: Audio waveform (1D numpy array, normalized to [-1, 1])
            sample_rate: Sample rate of audio (should be 16000 or 22050)
        
        Returns:
            Speaker embedding vector (192-dimensional numpy array)
        """
        # Ensure audio is float32 and in correct range
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        
        # Resample if necessary (ECAPA-TDNN expects 16kHz)
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            audio_tensor = torch.from_numpy(audio).unsqueeze(0)
            audio_tensor = resampler(audio_tensor).squeeze(0).numpy()
            sample_rate = 16000
        else:
            audio_tensor = audio
        
        # Convert to tensor and move to device
        audio_tensor = torch.from_numpy(audio_tensor).unsqueeze(0).to(self.device)
        
        # Extract embedding
        # The model returns logits, embeddings, and predictions
        embeddings = self.model.encode_batch(audio_tensor)
        
        # Get the embedding vector (remove batch dimension)
        embedding = embeddings.squeeze(0).cpu().numpy()
        
        # Normalize embedding to unit length (L2 normalization)
        # This is standard practice for speaker embeddings
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        
        logger.debug(f"Extracted embedding: shape={embedding.shape}, norm={np.linalg.norm(embedding):.4f}")
        
        return embedding
    
    @torch.no_grad()
    def encode_batch(self, audio_list: List[np.ndarray], 
                     sample_rate: int = 22050) -> np.ndarray:
        """
        Extract embeddings from multiple audio samples.
        
        Args:
            audio_list: List of audio waveforms
            sample_rate: Sample rate of audio
        
        Returns:
            Array of embeddings (n_samples, embedding_dim)
        """
        embeddings = []
        for audio in audio_list:
            embedding = self.encode(audio, sample_rate)
            embeddings.append(embedding)
        
        return np.array(embeddings)
    
    def encode_and_average(self, audio_list: List[np.ndarray],
                          sample_rate: int = 22050) -> np.ndarray:
        """
        Extract embeddings from multiple audio samples and average them.
        
        Averaging multiple samples improves robustness and captures
        consistent speaker characteristics across different utterances.
        
        Args:
            audio_list: List of audio waveforms from the same speaker
            sample_rate: Sample rate of audio
        
        Returns:
            Averaged speaker embedding vector
        """
        if not audio_list:
            raise ValueError("audio_list cannot be empty")
        
        embeddings = self.encode_batch(audio_list, sample_rate)
        
        # Average embeddings
        avg_embedding = np.mean(embeddings, axis=0)
        
        # Normalize to unit length
        avg_embedding = avg_embedding / (np.linalg.norm(avg_embedding) + 1e-8)
        
        logger.info(f"Averaged {len(audio_list)} embeddings")
        
        return avg_embedding
    
    def compute_similarity(self, embedding1: np.ndarray, 
                          embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Cosine similarity measures how similar two speaker embeddings are:
        - 1.0: Identical speakers (very high similarity)
        - 0.7-0.9: Same speaker, different utterances
        - 0.3-0.6: Different speakers with some similarity
        - <0.3: Very different speakers
        
        Args:
            embedding1: First speaker embedding
            embedding2: Second speaker embedding
        
        Returns:
            Cosine similarity score (0 to 1)
        """
        # Cosine similarity = dot product of normalized vectors
        similarity = np.dot(embedding1, embedding2)
        
        logger.debug(f"Speaker similarity: {similarity:.4f}")
        
        return float(similarity)
    
    def save_embedding(self, embedding: np.ndarray, output_path: Union[str, Path]):
        """
        Save speaker embedding to file.
        
        Args:
            embedding: Speaker embedding vector
            output_path: Path to save embedding (.npy file)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        np.save(str(output_path), embedding)
        logger.info(f"Saved speaker embedding to {output_path}")
    
    def load_embedding(self, embedding_path: Union[str, Path]) -> np.ndarray:
        """
        Load speaker embedding from file.
        
        Args:
            embedding_path: Path to embedding file (.npy)
        
        Returns:
            Speaker embedding vector
        """
        embedding_path = Path(embedding_path)
        if not embedding_path.exists():
            raise FileNotFoundError(f"Embedding file not found: {embedding_path}")
        
        embedding = np.load(str(embedding_path))
        logger.info(f"Loaded speaker embedding from {embedding_path}")
        
        return embedding

