"""
Emotion and Prosody Conditioning Module

Handles emotion detection, prosody prediction, and conditioning signals
for emotional speech synthesis. This is Stage 3 of the conversational AI pipeline.
"""

import torch
import numpy as np
from typing import Optional, Dict, List, Tuple, Union
import logging

logger = logging.getLogger(__name__)


class EmotionProsodyConditioner:
    """
    Emotion and prosody conditioning module for TTS.
    
    Converts detected emotions and contextual information into prosodic
    features (pitch, energy, duration) that condition the TTS model to
    generate emotionally expressive speech with natural prosody.
    
    Attributes:
        emotion_to_prosody: Mapping from emotions to prosodic parameters
        device: Computation device (CPU or GPU)
    """
    
    # Supported emotions
    EMOTIONS = [
        "neutral", "happy", "sad", "angry", "excited",
        "calm", "surprised", "worried", "friendly", "serious",
        "empathetic", "curious", "confused", "enthusiastic"
    ]
    
    # Prosody parameters for each emotion
    # Format: (pitch_shift, energy_scale, speed_factor, pitch_variance)
    EMOTION_PROSODY_MAP = {
        "neutral": (0.0, 1.0, 1.0, 0.5),      # Baseline
        "happy": (0.3, 1.2, 1.1, 0.8),        # Higher pitch, more energy, faster
        "sad": (-0.3, 0.8, 0.9, 0.3),         # Lower pitch, less energy, slower
        "angry": (0.2, 1.4, 1.2, 1.0),        # Higher pitch, much energy, faster
        "excited": (0.4, 1.3, 1.15, 0.9),     # Very high pitch, high energy
        "calm": (-0.1, 0.9, 0.95, 0.4),       # Slightly lower, quieter, slower
        "surprised": (0.5, 1.3, 1.05, 1.1),   # Very high pitch, high energy
        "worried": (-0.2, 0.85, 0.92, 0.6),   # Lower pitch, less energy
        "friendly": (0.15, 1.1, 1.05, 0.7),   # Slightly higher, warm
        "serious": (-0.15, 0.95, 0.98, 0.4),  # Lower, measured
        "empathetic": (-0.1, 0.95, 0.95, 0.5), # Gentle, understanding
        "curious": (0.2, 1.05, 1.0, 0.7),     # Slightly raised, questioning
        "confused": (0.0, 0.9, 0.93, 0.8),    # Variable, uncertain
        "enthusiastic": (0.35, 1.25, 1.12, 0.85) # High energy, fast
    }
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialize emotion-prosody conditioner.
        
        Args:
            device: Device to run on ('cpu', 'cuda', or None for auto-detection)
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.device = device
        logger.info(f"Initialized Emotion-Prosody Conditioner on device: {device}")
    
    def get_prosody_from_emotion(self, emotion: str, intensity: float = 1.0) -> Dict[str, float]:
        """
        Convert emotion label to prosodic parameters.
        
        Prosodic parameters control:
        - Pitch (F0): Fundamental frequency shifts
        - Energy: Amplitude/loudness
        - Speed: Speaking rate
        - Variance: Pitch variation (affects expressiveness)
        
        Args:
            emotion: Emotion label (e.g., "happy", "sad")
            intensity: Emotion intensity (0.0 to 1.0, default: 1.0)
        
        Returns:
            Dictionary with prosodic parameters:
            {
                'pitch_shift': float,      # Semitones to shift pitch
                'energy_scale': float,     # Energy multiplier
                'speed_factor': float,     # Speed multiplier
                'pitch_variance': float,   # Pitch variation (0-1)
                'emotion': str             # Normalized emotion label
            }
        """
        # Normalize emotion to lowercase
        emotion = emotion.lower().strip()
        
        # Default to neutral if emotion not recognized
        if emotion not in self.EMOTION_PROSODY_MAP:
            logger.warning(f"Unknown emotion '{emotion}', using 'neutral'")
            emotion = "neutral"
        
        # Get base prosody parameters
        pitch_shift, energy_scale, speed_factor, pitch_variance = \
            self.EMOTION_PROSODY_MAP[emotion]
        
        # Apply intensity scaling (interpolate towards neutral at low intensity)
        if intensity < 1.0:
            neutral_pitch, neutral_energy, neutral_speed, neutral_var = \
                self.EMOTION_PROSODY_MAP["neutral"]
            
            pitch_shift = neutral_pitch + (pitch_shift - neutral_pitch) * intensity
            energy_scale = neutral_energy + (energy_scale - neutral_energy) * intensity
            speed_factor = neutral_speed + (speed_factor - neutral_speed) * intensity
            pitch_variance = neutral_var + (pitch_variance - neutral_var) * intensity
        
        prosody_params = {
            'pitch_shift': float(pitch_shift),
            'energy_scale': float(energy_scale),
            'speed_factor': float(speed_factor),
            'pitch_variance': float(pitch_variance),
            'emotion': emotion,
            'intensity': float(intensity)
        }
        
        logger.debug(f"Prosody for '{emotion}' (intensity={intensity:.2f}): "
                    f"pitch={pitch_shift:.2f}, energy={energy_scale:.2f}, "
                    f"speed={speed_factor:.2f}")
        
        return prosody_params
    
    def detect_emotion_from_text(self, text: str, 
                                  context: Optional[str] = None) -> Tuple[str, float]:
        """
        Detect emotion from text and context.
        
        Uses rule-based heuristics and keyword matching. In a production
        system, this would use a trained emotion classification model.
        
        Args:
            text: Input text to analyze
            context: Optional conversational context
        
        Returns:
            Tuple of (emotion_label, intensity)
        """
        text_lower = text.lower()
        
        # Emotion keywords and patterns
        emotion_keywords = {
            "happy": ["happy", "great", "wonderful", "excited", "awesome", "fantastic", "😊", "😄"],
            "sad": ["sad", "sorry", "unfortunate", "sadly", "😢", "😞"],
            "angry": ["angry", "frustrated", "annoyed", "mad", "upset", "😠", "😡"],
            "excited": ["excited", "amazing", "incredible", "wow", "🎉", "🔥"],
            "surprised": ["surprised", "wow", "really", "unbelievable", "😮", "🤯"],
            "worried": ["worried", "concerned", "anxious", "nervous", "😰"],
            "friendly": ["hello", "hi", "thanks", "please", "help", "😊"],
            "serious": ["important", "critical", "serious", "matter", "issue"],
            "curious": ["why", "how", "what", "wonder", "curious", "🤔"],
            "calm": ["calm", "relaxed", "peaceful", "gentle", "😌"]
        }
        
        # Score emotions based on keyword matches
        emotion_scores = {emotion: 0 for emotion in self.EMOTIONS}
        
        for emotion, keywords in emotion_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    emotion_scores[emotion] += 1
        
        # Check for question marks (curious)
        if "?" in text:
            emotion_scores["curious"] += 1
        
        # Check for exclamation marks (excited/happy/angry)
        if "!" in text:
            emotion_scores["excited"] += 0.5
            emotion_scores["happy"] += 0.5
        
        # Find dominant emotion
        max_score = max(emotion_scores.values())
        if max_score > 0:
            detected_emotion = max(emotion_scores, key=emotion_scores.get)
            intensity = min(1.0, max_score / 3.0)  # Normalize to 0-1
        else:
            detected_emotion = "neutral"
            intensity = 0.5
        
        logger.debug(f"Detected emotion: {detected_emotion} (intensity={intensity:.2f}) from text: {text[:50]}")
        
        return detected_emotion, intensity
    
    def combine_prosody(self, emotion: str, intensity: float = 1.0,
                       custom_pitch: Optional[float] = None,
                       custom_energy: Optional[float] = None,
                       custom_speed: Optional[float] = None) -> Dict[str, float]:
        """
        Get prosody parameters with optional custom overrides.
        
        Args:
            emotion: Base emotion label
            intensity: Emotion intensity (0.0 to 1.0)
            custom_pitch: Optional custom pitch shift (overrides emotion-based)
            custom_energy: Optional custom energy scale (overrides emotion-based)
            custom_speed: Optional custom speed factor (overrides emotion-based)
        
        Returns:
            Dictionary with prosodic parameters
        """
        prosody = self.get_prosody_from_emotion(emotion, intensity)
        
        # Apply custom overrides if provided
        if custom_pitch is not None:
            prosody['pitch_shift'] = custom_pitch
        if custom_energy is not None:
            prosody['energy_scale'] = custom_energy
        if custom_speed is not None:
            prosody['speed_factor'] = custom_speed
        
        return prosody
    
    def generate_prosody_embedding(self, prosody_params: Dict[str, float]) -> np.ndarray:
        """
        Convert prosody parameters to embedding vector for model conditioning.
        
        In a full implementation, this would use a learned embedding space.
        For now, we return a simple feature vector.
        
        Args:
            prosody_params: Dictionary with prosodic parameters
        
        Returns:
            Prosody embedding vector (numpy array)
        """
        # Simple feature vector representation
        # In practice, this would be learned embeddings from a prosody model
        embedding = np.array([
            prosody_params['pitch_shift'],
            prosody_params['energy_scale'],
            prosody_params['speed_factor'],
            prosody_params['pitch_variance'],
            prosody_params.get('intensity', 1.0)
        ], dtype=np.float32)
        
        # Normalize
        embedding = (embedding - embedding.mean()) / (embedding.std() + 1e-8)
        
        return embedding

