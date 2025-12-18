"""
CLI Script: Train/Extract Speaker Embedding

This script processes audio samples from a speaker and extracts their
speaker embedding, which can be used for voice cloning.
"""

import argparse
import logging
import sys
from pathlib import Path
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.speaker_encoder import SpeakerEncoder
from utils.audio_processing import process_audio_directory

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_ethics_warning():
    """Print ethics and consent warning."""
    print("\n" + "="*70)
    print("⚠️  ETHICS & CONSENT WARNING")
    print("="*70)
    print("""
This voice cloning system requires explicit consent from the speaker whose
voice is being cloned.

BEFORE PROCEEDING:
1. ✓ Obtain written consent from the speaker
2. ✓ Explain how the voice data will be used
3. ✓ Ensure compliance with privacy laws (GDPR, CCPA, etc.)
4. ✓ Clearly label all AI-generated speech

DO NOT USE FOR:
✗ Impersonation without consent
✗ Fraud or deception
✗ Creating misleading content
✗ Violating privacy rights

This system is for educational and research purposes only.
    """)
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Extract speaker embedding from audio samples for voice cloning',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract embedding from audio directory
  python train_speaker.py --speaker_name john_doe --audio_dir data/speakers/john_doe/
  
  # Extract embedding with custom output location
  python train_speaker.py --speaker_name jane --audio_dir data/jane/ --output embeddings/jane.npy
        """
    )
    
    parser.add_argument(
        '--speaker_name',
        type=str,
        required=True,
        help='Name/ID of the speaker'
    )
    
    parser.add_argument(
        '--audio_dir',
        type=str,
        required=True,
        help='Directory containing audio samples for this speaker'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for speaker embedding (default: outputs/embeddings/{speaker_name}.npy)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        choices=['cpu', 'cuda'],
        help='Device to use (default: auto-detect)'
    )
    
    parser.add_argument(
        '--skip_warning',
        action='store_true',
        help='Skip ethics warning (not recommended)'
    )
    
    args = parser.parse_args()
    
    # Print ethics warning
    if not args.skip_warning:
        print_ethics_warning()
        response = input("Do you have proper consent to proceed? (yes/no): ")
        if response.lower() not in ['yes', 'y']:
            print("Exiting. Please obtain proper consent before using this system.")
            sys.exit(1)
    
    # Setup paths
    audio_dir = Path(args.audio_dir)
    if not audio_dir.exists():
        logger.error(f"Audio directory not found: {audio_dir}")
        sys.exit(1)
    
    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = Path("outputs/embeddings") / f"{args.speaker_name}.npy"
    
    logger.info("="*70)
    logger.info("SPEAKER EMBEDDING EXTRACTION")
    logger.info("="*70)
    logger.info(f"Speaker: {args.speaker_name}")
    logger.info(f"Audio Directory: {audio_dir}")
    logger.info(f"Output Path: {output_path}")
    logger.info("="*70)
    
    try:
        # Step 1: Process audio files
        logger.info("\n[Step 1/3] Processing audio files...")
        audio_samples = process_audio_directory(audio_dir)
        
        total_duration = sum(len(a) for a in audio_samples) / 22050
        logger.info(f"✓ Processed {len(audio_samples)} audio files ({total_duration:.2f}s total)")
        
        # Validate duration
        if total_duration < 0.5:  # Less than 30 seconds
            logger.warning(f"⚠️  Very short audio duration ({total_duration:.2f}s). "
                          "Recommend at least 30 seconds for good results.")
        
        # Step 2: Initialize speaker encoder
        logger.info("\n[Step 2/3] Loading speaker encoder model...")
        encoder = SpeakerEncoder(device=args.device)
        logger.info("✓ Speaker encoder loaded")
        
        # Step 3: Extract and average embeddings
        logger.info("\n[Step 3/3] Extracting speaker embeddings...")
        speaker_embedding = encoder.encode_and_average(audio_samples)
        logger.info(f"✓ Extracted speaker embedding (shape: {speaker_embedding.shape})")
        
        # Step 4: Save embedding
        logger.info(f"\n[Saving] Saving embedding to {output_path}...")
        encoder.save_embedding(speaker_embedding, output_path)
        logger.info("✓ Embedding saved successfully")
        
        # Summary
        logger.info("\n" + "="*70)
        logger.info("✓ SUCCESS - Speaker embedding extracted and saved")
        logger.info("="*70)
        logger.info(f"Embedding file: {output_path}")
        logger.info(f"Embedding dimension: {speaker_embedding.shape[0]}")
        logger.info(f"Audio samples processed: {len(audio_samples)}")
        logger.info(f"Total audio duration: {total_duration:.2f}s")
        logger.info("\nYou can now use this embedding for voice cloning with synthesize.py")
        logger.info("="*70 + "\n")
        
    except Exception as e:
        logger.error(f"\n✗ ERROR: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

