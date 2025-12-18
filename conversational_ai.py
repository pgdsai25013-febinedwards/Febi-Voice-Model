"""
Conversational AI Interface

Main entry point for the 4-stage conversational AI pipeline:
1. ASR (Speech-to-Text)
2. Conversational LLM (Dialogue + Emotion)
3. Emotion/Prosody Conditioning
4. Neural Speech Generation (TTS)

This script provides both CLI and programmatic interfaces.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.asr_model import ASRModel
from models.conversational_llm import ConversationalLLM
from models.emotion_prosody import EmotionProsodyConditioner
from models.tts_model import TTSModel
from utils.audio_processing import save_audio, load_audio

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ConversationalAI:
    """
    Complete conversational AI system with 4-stage pipeline.
    
    Stages:
    1. ASR: Speech-to-Text
    2. LLM: Dialogue generation with emotion detection
    3. Emotion/Prosody: Prosody conditioning from emotions
    4. TTS: Neural speech synthesis with emotion
    """
    
    def __init__(self, 
                 asr_model_type: str = "whisper",
                 llm_model_type: str = "local",
                 device: Optional[str] = None):
        """
        Initialize conversational AI system.
        
        Args:
            asr_model_type: ASR model type ("whisper", "speechbrain", "wav2vec2")
            llm_model_type: LLM model type ("local", "openai", "anthropic")
            device: Device to run on (None for auto-detect)
        """
        logger.info("="*70)
        logger.info("Initializing Conversational AI System")
        logger.info("="*70)
        
        # Stage 1: ASR
        logger.info("\n[Stage 1/4] Loading ASR Model...")
        self.asr = ASRModel(model_type=asr_model_type, device=device)
        logger.info("✓ ASR Model loaded")
        
        # Stage 2: Conversational LLM
        logger.info("\n[Stage 2/4] Loading Conversational LLM...")
        self.llm = ConversationalLLM(model_type=llm_model_type, device=device)
        logger.info("✓ LLM loaded")
        
        # Stage 3: Emotion/Prosody Conditioner
        logger.info("\n[Stage 3/4] Loading Emotion/Prosody Conditioner...")
        self.prosody = EmotionProsodyConditioner(device=device)
        logger.info("✓ Prosody Conditioner loaded")
        
        # Stage 4: TTS
        logger.info("\n[Stage 4/4] Loading TTS Model...")
        self.tts = TTSModel(device=device)
        logger.info("✓ TTS Model loaded")
        
        logger.info("\n" + "="*70)
        logger.info("✓ All components loaded - System ready!")
        logger.info("="*70 + "\n")
    
    def process_audio_input(self, audio: bytes, sample_rate: int = 16000) -> tuple:
        """
        Process audio input through the full pipeline.
        
        Args:
            audio: Audio waveform (numpy array) or bytes
            sample_rate: Sample rate of audio
        
        Returns:
            Tuple of (response_text, response_audio, emotion, prosody_params)
        """
        # Stage 1: Speech-to-Text
        logger.info("[Stage 1] Transcribing speech...")
        if isinstance(audio, bytes):
            import numpy as np
            import soundfile as sf
            import io
            audio_array, sr = sf.read(io.BytesIO(audio))
            if sample_rate is None:
                sample_rate = sr
        else:
            audio_array = audio
        
        user_text = self.asr.transcribe(audio_array, sample_rate=sample_rate)
        logger.info(f"✓ Transcribed: {user_text}")
        
        # Stage 2: Generate response with emotion
        logger.info("[Stage 2] Generating conversational response...")
        response_dict = self.llm.generate_response(user_text)
        response_text = response_dict["text"]
        detected_emotion = response_dict["emotion"]
        logger.info(f"✓ Generated response (emotion: {detected_emotion}): {response_text}")
        
        # Stage 3: Get prosody parameters from emotion
        logger.info("[Stage 3] Computing prosody parameters...")
        emotion_intensity = response_dict.get("emotion_confidence", 0.8)
        prosody_params = self.prosody.get_prosody_from_emotion(
            detected_emotion, 
            intensity=emotion_intensity
        )
        logger.info(f"✓ Prosody: {prosody_params}")
        
        # Stage 4: Synthesize speech with emotion
        logger.info("[Stage 4] Synthesizing emotional speech...")
        response_audio = self.tts.synthesize(
            response_text,
            emotion=detected_emotion,
            prosody_params=prosody_params
        )
        logger.info(f"✓ Generated {len(response_audio)/self.tts.output_sample_rate:.2f}s of audio")
        
        return response_text, response_audio, detected_emotion, prosody_params
    
    def process_text_input(self, text: str) -> tuple:
        """
        Process text input (skip ASR stage).
        
        Args:
            text: Input text
        
        Returns:
            Tuple of (response_text, response_audio, emotion, prosody_params)
        """
        # Stage 2: Generate response with emotion
        logger.info("[Stage 2] Generating conversational response...")
        response_dict = self.llm.generate_response(text)
        response_text = response_dict["text"]
        detected_emotion = response_dict["emotion"]
        logger.info(f"✓ Generated response (emotion: {detected_emotion}): {response_text}")
        
        # Stage 3: Get prosody parameters
        logger.info("[Stage 3] Computing prosody parameters...")
        emotion_intensity = response_dict.get("emotion_confidence", 0.8)
        prosody_params = self.prosody.get_prosody_from_emotion(
            detected_emotion,
            intensity=emotion_intensity
        )
        logger.info(f"✓ Prosody: {prosody_params}")
        
        # Stage 4: Synthesize speech
        logger.info("[Stage 4] Synthesizing emotional speech...")
        response_audio = self.tts.synthesize(
            response_text,
            emotion=detected_emotion,
            prosody_params=prosody_params
        )
        logger.info(f"✓ Generated {len(response_audio)/self.tts.output_sample_rate:.2f}s of audio")
        
        return response_text, response_audio, detected_emotion, prosody_params
    
    def reset_conversation(self):
        """Reset conversation history."""
        self.llm.reset_conversation()
        logger.info("Conversation history reset")


def main():
    parser = argparse.ArgumentParser(
        description='Conversational AI with emotional prosody',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Text input
  python conversational_ai.py --text "Hello, how are you?"
  
  # Audio input
  python conversational_ai.py --audio input.wav --output response.wav
  
  # Interactive mode
  python conversational_ai.py --interactive
        """
    )
    
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--text', type=str, help='Input text')
    input_group.add_argument('--audio', type=str, help='Input audio file path')
    input_group.add_argument('--interactive', action='store_true', 
                            help='Interactive conversation mode')
    
    parser.add_argument('--output', type=str, default='response.wav',
                       help='Output audio file (default: response.wav)')
    parser.add_argument('--asr-model', type=str, default='whisper',
                       choices=['whisper', 'speechbrain', 'wav2vec2'],
                       help='ASR model type')
    parser.add_argument('--llm-model', type=str, default='local',
                       choices=['local', 'openai', 'anthropic'],
                       help='LLM model type')
    parser.add_argument('--device', type=str, default=None,
                       choices=['cpu', 'cuda'],
                       help='Device to use')
    
    args = parser.parse_args()
    
    # Initialize system
    try:
        ai = ConversationalAI(
            asr_model_type=args.asr_model,
            llm_model_type=args.llm_model,
            device=args.device
        )
    except Exception as e:
        logger.error(f"Failed to initialize system: {e}")
        sys.exit(1)
    
    # Interactive mode
    if args.interactive:
        print("\n" + "="*70)
        print("Conversational AI - Interactive Mode")
        print("="*70)
        print("Type 'quit' or 'exit' to end the conversation")
        print("Type 'reset' to clear conversation history")
        print("="*70 + "\n")
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if user_input.lower() in ['quit', 'exit']:
                    print("\nGoodbye!")
                    break
                
                if user_input.lower() == 'reset':
                    ai.reset_conversation()
                    print("Conversation history cleared.\n")
                    continue
                
                if not user_input:
                    continue
                
                # Process text input
                response_text, response_audio, emotion, prosody = ai.process_text_input(user_input)
                
                # Save audio
                output_path = Path("outputs/audio") / f"response_{len(ai.llm.conversation_history)//2}.wav"
                save_audio(response_audio, output_path, 
                          sample_rate=ai.tts.output_sample_rate)
                
                # Display response
                print(f"\nAI ({emotion}): {response_text}")
                print(f"Audio saved to: {output_path}\n")
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                logger.error(f"Error: {e}", exc_info=True)
                print(f"Error: {e}\n")
    
    # Single input mode
    else:
        try:
            if args.text:
                # Text input
                response_text, response_audio, emotion, prosody = ai.process_text_input(args.text)
                
            elif args.audio:
                # Audio input
                audio_array = load_audio(args.audio)
                sample_rate = 22050  # Default
                response_text, response_audio, emotion, prosody = ai.process_audio_input(
                    audio_array, sample_rate
                )
            
            # Save output
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            save_audio(response_audio, output_path, 
                      sample_rate=ai.tts.output_sample_rate)
            
            # Print summary
            print("\n" + "="*70)
            print("CONVERSATION COMPLETE")
            print("="*70)
            print(f"Response: {response_text}")
            print(f"Emotion: {emotion}")
            print(f"Prosody: pitch={prosody['pitch_shift']:.2f}, "
                  f"energy={prosody['energy_scale']:.2f}, "
                  f"speed={prosody['speed_factor']:.2f}")
            print(f"Audio saved to: {output_path}")
            print("="*70 + "\n")
            
        except Exception as e:
            logger.error(f"Error: {e}", exc_info=True)
            sys.exit(1)


if __name__ == "__main__":
    main()

