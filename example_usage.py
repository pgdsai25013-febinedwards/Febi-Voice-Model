"""
Example Usage Script

This script demonstrates how to use the voice cloning system programmatically.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.speaker_encoder import SpeakerEncoder
from models.tts_model import TTSModel
from utils.audio_processing import process_audio_directory, save_audio
from utils.text_processing import normalize_text
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def example_speaker_embedding_extraction():
    """
    Example: Extract speaker embedding from audio samples.
    """
    print("\n" + "="*70)
    print("Example 1: Speaker Embedding Extraction")
    print("="*70)
    
    # Example speaker directory
    speaker_name = "example_speaker"
    audio_dir = Path("data/speakers") / speaker_name
    
    if not audio_dir.exists():
        print(f"⚠️  Speaker directory not found: {audio_dir}")
        print("   Please add audio files to this directory first")
        return
    
    try:
        # Step 1: Process audio files
        print("\n[Step 1] Processing audio files...")
        audio_samples = process_audio_directory(audio_dir)
        print(f"✓ Processed {len(audio_samples)} audio files")
        
        # Step 2: Initialize speaker encoder
        print("\n[Step 2] Loading speaker encoder...")
        encoder = SpeakerEncoder(device='cpu')  # Use 'cuda' if GPU available
        print("✓ Speaker encoder loaded")
        
        # Step 3: Extract embedding
        print("\n[Step 3] Extracting speaker embedding...")
        embedding = encoder.encode_and_average(audio_samples)
        print(f"✓ Extracted embedding (shape: {embedding.shape})")
        
        # Step 4: Save embedding
        output_path = Path("outputs/embeddings") / f"{speaker_name}.npy"
        encoder.save_embedding(embedding, output_path)
        print(f"✓ Saved embedding to {output_path}")
        
    except Exception as e:
        print(f"✗ Error: {e}")


def example_speech_synthesis():
    """
    Example: Synthesize speech from text using cloned voice.
    """
    print("\n" + "="*70)
    print("Example 2: Speech Synthesis with Voice Cloning")
    print("="*70)
    
    speaker_name = "example_speaker"
    embedding_path = Path("outputs/embeddings") / f"{speaker_name}.npy"
    ref_audio_dir = Path("data/speakers") / speaker_name
    
    if not embedding_path.exists() and not ref_audio_dir.exists():
        print(f"⚠️  Speaker embedding not found: {embedding_path}")
        print("   Please run train_speaker.py first or add audio files")
        return
    
    try:
        # Step 1: Initialize TTS model
        print("\n[Step 1] Loading TTS model...")
        tts = TTSModel(model_name="tts_models/en/ljspeech/tacotron2-DDC", device='cpu')
        print("✓ TTS model loaded")
        
        # Step 2: Prepare text
        text = "Hello! This is a demonstration of the voice cloning system. " \
               "The system can generate speech that sounds like the target speaker."
        text = normalize_text(text)
        print(f"\n[Step 2] Text to synthesize:\n   {text}")
        
        # Step 3: Find reference audio
        if ref_audio_dir.exists():
            audio_files = (list(ref_audio_dir.glob("*.wav")) + 
                          list(ref_audio_dir.glob("*.mp3")))
            if audio_files:
                ref_audio = audio_files[0]
                print(f"\n[Step 3] Using reference audio: {ref_audio}")
            else:
                ref_audio = None
                print("\n[Step 3] No reference audio found, using default voice")
        else:
            ref_audio = None
        
        # Step 4: Synthesize
        print("\n[Step 4] Synthesizing speech...")
        if ref_audio:
            audio = tts.synthesize(text, speaker_wav=str(ref_audio))
        else:
            audio = tts.synthesize(text)
        print(f"✓ Generated audio ({len(audio)/tts.output_sample_rate:.2f}s)")
        
        # Step 5: Save output
        output_path = "example_output.wav"
        save_audio(audio, output_path, sample_rate=tts.output_sample_rate)
        print(f"✓ Saved to {output_path}")
        
        print("\n⚠️  Remember to label this as AI-generated speech!")
        
    except Exception as e:
        print(f"✗ Error: {e}")


def example_speaker_similarity():
    """
    Example: Compute speaker similarity between two embeddings.
    """
    print("\n" + "="*70)
    print("Example 3: Speaker Similarity Computation")
    print("="*70)
    
    try:
        # Initialize encoder
        encoder = SpeakerEncoder(device='cpu')
        
        # Example: Compare two embeddings
        # In practice, you'd load embeddings from different speakers or
        # compare original vs synthesized speech
        
        embedding_path1 = Path("outputs/embeddings") / "speaker1.npy"
        embedding_path2 = Path("outputs/embeddings") / "speaker2.npy"
        
        if embedding_path1.exists() and embedding_path2.exists():
            emb1 = encoder.load_embedding(embedding_path1)
            emb2 = encoder.load_embedding(embedding_path2)
            
            similarity = encoder.compute_similarity(emb1, emb2)
            
            print(f"\nSpeaker similarity: {similarity:.4f}")
            if similarity > 0.8:
                print("✓ High similarity - likely same speaker")
            elif similarity > 0.6:
                print("~ Moderate similarity - some similarities")
            else:
                print("✗ Low similarity - different speakers")
        else:
            print("⚠️  Embedding files not found")
            print("   This example requires two speaker embeddings to compare")
            
    except Exception as e:
        print(f"✗ Error: {e}")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("VOICE CLONING SYSTEM - EXAMPLE USAGE")
    print("="*70)
    print("\nThis script demonstrates the main functionalities of the voice cloning system.")
    print("Note: Some examples require data to be set up first.\n")
    
    # Run examples
    example_speaker_embedding_extraction()
    example_speech_synthesis()
    example_speaker_similarity()
    
    print("\n" + "="*70)
    print("Examples completed!")
    print("="*70 + "\n")

