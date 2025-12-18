"""
Evaluation metrics for voice cloning system.

This module provides utilities for evaluating:
- Mean Opinion Score (MOS) explanations
- Speaker similarity metrics
- Intelligibility measures
"""

import numpy as np
import logging
from typing import Tuple, Dict

logger = logging.getLogger(__name__)


def cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """
    Compute cosine similarity between two embeddings.
    
    Cosine similarity measures the angle between two vectors:
    - 1.0: Identical direction (same speaker, same utterance)
    - 0.9-1.0: Same speaker, different utterances
    - 0.7-0.9: Very similar speakers
    - 0.5-0.7: Somewhat similar
    - 0.0-0.5: Different speakers
    
    Args:
        embedding1: First embedding vector
        embedding2: Second embedding vector
    
    Returns:
        Cosine similarity score (0 to 1)
    """
    # Normalize embeddings
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    # Cosine similarity = dot product of normalized vectors
    similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)
    
    return float(np.clip(similarity, -1.0, 1.0))


def explain_mos():
    """
    Explain Mean Opinion Score (MOS) evaluation metric.
    
    Returns:
        Explanation string
    """
    explanation = """
    MEAN OPINION SCORE (MOS)
    ========================
    
    MOS is a subjective quality measure used to evaluate speech synthesis systems.
    
    How it works:
    1. Human listeners rate speech samples on a scale of 1-5
    2. Scores are averaged across all listeners and samples
    3. Higher scores indicate better quality
    
    Rating Scale:
    - 5.0: Excellent (indistinguishable from human)
    - 4.0-4.9: Good (natural with minor artifacts)
    - 3.0-3.9: Fair (understandable but clearly synthetic)
    - 2.0-2.9: Poor (difficult to understand)
    - 1.0-1.9: Bad (unintelligible)
    
    Typical MOS for modern voice cloning systems: 3.5-4.5
    
    Factors affecting MOS:
    - Naturalness (prosody, rhythm, intonation)
    - Intelligibility (clarity of speech)
    - Speaker similarity (how well it matches target voice)
    - Audio quality (absence of artifacts, noise)
    """
    return explanation


def explain_speaker_similarity():
    """
    Explain speaker similarity evaluation metric.
    
    Returns:
        Explanation string
    """
    explanation = """
    SPEAKER SIMILARITY
    ==================
    
    Speaker similarity measures how well the cloned voice matches the original speaker.
    
    Metric: Cosine Similarity of Speaker Embeddings
    
    How it works:
    1. Extract embeddings from original and synthesized speech
    2. Compute cosine similarity between embeddings
    3. Higher similarity = better voice cloning
    
    Interpretation:
    - 0.90-1.00: Excellent match (very similar voice)
    - 0.80-0.89: Good match (recognizable as same speaker)
    - 0.70-0.79: Fair match (some similarities)
    - 0.60-0.69: Poor match (noticeable differences)
    - <0.60: Bad match (doesn't sound like same speaker)
    
    Factors affecting similarity:
    - Quality of input audio samples
    - Duration of training data
    - Model architecture and training
    - Speaker characteristics (accent, pitch range)
    """
    return explanation


def explain_intelligibility():
    """
    Explain intelligibility evaluation metrics.
    
    Returns:
        Explanation string
    """
    explanation = """
    INTELLIGIBILITY METRICS
    =======================
    
    Intelligibility measures how understandable the synthesized speech is.
    
    Primary Metric: Word Error Rate (WER)
    
    How WER is calculated:
    1. Transcribe synthesized audio using Automatic Speech Recognition (ASR)
    2. Compare transcription with original text
    3. Calculate: WER = (Substitutions + Insertions + Deletions) / Total Words
    
    Interpretation:
    - 0-5%: Excellent intelligibility
    - 5-10%: Good intelligibility
    - 10-20%: Fair intelligibility
    - 20-30%: Poor intelligibility
    - >30%: Bad intelligibility
    
    Other Metrics:
    - Character Error Rate (CER): Similar to WER but at character level
    - Phoneme Error Rate (PER): Measures pronunciation accuracy
    - Sentence Error Rate (SER): Percentage of completely incorrect sentences
    
    Factors affecting intelligibility:
    - Pronunciation accuracy
    - Speech clarity and articulation
    - Audio artifacts (noise, distortion)
    - Prosody and rhythm
    """
    return explanation


def compute_speaker_similarity(original_embedding: np.ndarray,
                               synthesized_embedding: np.ndarray) -> Dict[str, float]:
    """
    Compute speaker similarity metrics between original and synthesized speech.
    
    Args:
        original_embedding: Embedding from original speaker audio
        synthesized_embedding: Embedding from synthesized audio
    
    Returns:
        Dictionary with similarity metrics
    """
    similarity = cosine_similarity(original_embedding, synthesized_embedding)
    
    # Categorize similarity
    if similarity >= 0.90:
        category = "Excellent"
    elif similarity >= 0.80:
        category = "Good"
    elif similarity >= 0.70:
        category = "Fair"
    elif similarity >= 0.60:
        category = "Poor"
    else:
        category = "Bad"
    
    return {
        'cosine_similarity': similarity,
        'category': category
    }


def print_evaluation_summary(original_embedding: np.ndarray,
                            synthesized_embedding: np.ndarray = None):
    """
    Print comprehensive evaluation summary.
    
    Args:
        original_embedding: Original speaker embedding
        synthesized_embedding: Synthesized speech embedding (optional)
    """
    print("\n" + "="*70)
    print("EVALUATION METRICS SUMMARY")
    print("="*70)
    
    print("\n1. SPEAKER SIMILARITY:")
    print(explain_speaker_similarity())
    
    if synthesized_embedding is not None:
        metrics = compute_speaker_similarity(original_embedding, synthesized_embedding)
        print(f"\n   Current Similarity: {metrics['cosine_similarity']:.4f} ({metrics['category']})")
    
    print("\n2. MEAN OPINION SCORE (MOS):")
    print(explain_mos())
    
    print("\n3. INTELLIGIBILITY:")
    print(explain_intelligibility())
    
    print("\n" + "="*70 + "\n")

