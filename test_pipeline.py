"""
Test script for the Conversational AI Pipeline

Tests each stage independently and then the full integration.
"""

import sys
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_imports():
    """Test if all required modules can be imported."""
    logger.info("="*70)
    logger.info("TEST 1: Checking Module Imports")
    logger.info("="*70)
    
    results = {}
    
    # Test basic imports
    modules = [
        ('torch', 'PyTorch'),
        ('numpy', 'NumPy'),
        ('soundfile', 'SoundFile'),
        ('librosa', 'Librosa'),
        ('pyttsx3', 'pyttsx3 (TTS Fallback)'),
    ]
    
    for module_name, display_name in modules:
        try:
            __import__(module_name)
            logger.info(f"✓ {display_name} - OK")
            results[module_name] = True
        except ImportError as e:
            logger.error(f"✗ {display_name} - FAILED: {e}")
            results[module_name] = False
    
    # Test optional imports
    optional_modules = [
        ('transformers', 'Transformers (for LLM)'),
        ('whisper', 'OpenAI Whisper (for ASR)'),
        ('speechbrain', 'SpeechBrain'),
    ]
    
    logger.info("\nOptional modules:")
    for module_name, display_name in optional_modules:
        try:
            __import__(module_name)
            logger.info(f"✓ {display_name} - OK")
            results[module_name] = True
        except ImportError:
            logger.warning(f"⚠ {display_name} - Not available (optional)")
            results[module_name] = False
    
    return results

def test_project_modules():
    """Test if project modules can be imported."""
    logger.info("\n" + "="*70)
    logger.info("TEST 2: Checking Project Modules")
    logger.info("="*70)
    
    results = {}
    
    modules = [
        ('models.asr_model', 'ASR Model'),
        ('models.conversational_llm', 'Conversational LLM'),
        ('models.emotion_prosody', 'Emotion/Prosody Conditioner'),
        ('models.tts_model', 'TTS Model'),
        ('utils.audio_processing', 'Audio Processing Utils'),
        ('utils.text_processing', 'Text Processing Utils'),
    ]
    
    for module_name, display_name in modules:
        try:
            __import__(module_name)
            logger.info(f"✓ {display_name} - OK")
            results[module_name] = True
        except Exception as e:
            logger.error(f"✗ {display_name} - FAILED: {e}")
            results[module_name] = False
    
    return results

def test_stage_2_llm():
    """Test Stage 2: Conversational LLM with emotion detection."""
    logger.info("\n" + "="*70)
    logger.info("TEST 3: Stage 2 - Conversational LLM")
    logger.info("="*70)
    
    try:
        from models.conversational_llm import ConversationalLLM
        
        logger.info("Initializing LLM (this may take a moment)...")
        llm = ConversationalLLM(model_type="local")
        
        # Test conversation
        test_inputs = [
            "Hello! How are you today?",
            "I'm so excited about this project!",
            "I'm feeling a bit sad today.",
        ]
        
        for i, text in enumerate(test_inputs, 1):
            logger.info(f"\nTest {i}: '{text}'")
            response = llm.generate_response(text)
            logger.info(f"Response: {response['text']}")
            logger.info(f"Emotion: {response['emotion']} (confidence: {response.get('emotion_confidence', 'N/A')})")
        
        logger.info("\n✓ Stage 2 (LLM) - PASSED")
        return True
        
    except Exception as e:
        logger.error(f"✗ Stage 2 (LLM) - FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_stage_3_prosody():
    """Test Stage 3: Emotion/Prosody Conditioning."""
    logger.info("\n" + "="*70)
    logger.info("TEST 4: Stage 3 - Emotion/Prosody Conditioning")
    logger.info("="*70)
    
    try:
        from models.emotion_prosody import EmotionProsodyConditioner
        
        logger.info("Initializing Prosody Conditioner...")
        prosody = EmotionProsodyConditioner()
        
        # Test different emotions
        emotions = ['happy', 'sad', 'excited', 'angry', 'neutral']
        
        for emotion in emotions:
            params = prosody.get_prosody_from_emotion(emotion, intensity=0.8)
            logger.info(f"\n{emotion.upper()}:")
            logger.info(f"  Pitch shift: {params['pitch_shift']:+.2f} semitones")
            logger.info(f"  Energy scale: {params['energy_scale']:.2f}x")
            logger.info(f"  Speed factor: {params['speed_factor']:.2f}x")
            logger.info(f"  Pitch variance: {params['pitch_variance']:.2f}")
        
        logger.info("\n✓ Stage 3 (Prosody) - PASSED")
        return True
        
    except Exception as e:
        logger.error(f"✗ Stage 3 (Prosody) - FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_stage_4_tts():
    """Test Stage 4: TTS (Text-to-Speech)."""
    logger.info("\n" + "="*70)
    logger.info("TEST 5: Stage 4 - TTS (Text-to-Speech)")
    logger.info("="*70)
    
    try:
        from models.tts_model import TTSModel
        from utils.audio_processing import save_audio
        
        logger.info("Initializing TTS Model...")
        tts = TTSModel()
        
        # Test synthesis
        test_text = "Hello! This is a test of the text to speech system."
        logger.info(f"\nSynthesizing: '{test_text}'")
        
        audio = tts.synthesize(test_text)
        
        # Save test audio
        output_dir = Path("outputs/audio")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "test_tts_output.wav"
        
        save_audio(audio, output_path, sample_rate=tts.output_sample_rate)
        
        logger.info(f"✓ Generated {len(audio)/tts.output_sample_rate:.2f}s of audio")
        logger.info(f"✓ Saved to: {output_path}")
        logger.info("\n✓ Stage 4 (TTS) - PASSED")
        return True
        
    except Exception as e:
        logger.error(f"✗ Stage 4 (TTS) - FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_full_pipeline():
    """Test the full conversational AI pipeline."""
    logger.info("\n" + "="*70)
    logger.info("TEST 6: Full Pipeline Integration")
    logger.info("="*70)
    
    try:
        from conversational_ai import ConversationalAI
        from utils.audio_processing import save_audio
        
        logger.info("Initializing full Conversational AI system...")
        logger.info("(This may take a few moments to load all models)\n")
        
        ai = ConversationalAI(
            asr_model_type="whisper",
            llm_model_type="local"
        )
        
        # Test text input
        test_text = "I'm really excited to test this conversational AI system!"
        logger.info(f"\nUser input: '{test_text}'")
        
        response_text, response_audio, emotion, prosody = ai.process_text_input(test_text)
        
        # Save output
        output_dir = Path("outputs/audio")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "test_full_pipeline.wav"
        
        save_audio(response_audio, output_path, sample_rate=ai.tts.output_sample_rate)
        
        # Display results
        logger.info("\n" + "-"*70)
        logger.info("RESULTS:")
        logger.info("-"*70)
        logger.info(f"AI Response: {response_text}")
        logger.info(f"Detected Emotion: {emotion}")
        logger.info(f"Prosody Parameters:")
        logger.info(f"  - Pitch shift: {prosody['pitch_shift']:+.2f} semitones")
        logger.info(f"  - Energy scale: {prosody['energy_scale']:.2f}x")
        logger.info(f"  - Speed factor: {prosody['speed_factor']:.2f}x")
        logger.info(f"Audio saved to: {output_path}")
        logger.info("-"*70)
        
        logger.info("\n✓ Full Pipeline Integration - PASSED")
        return True
        
    except Exception as e:
        logger.error(f"✗ Full Pipeline Integration - FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    logger.info("\n" + "="*70)
    logger.info("CONVERSATIONAL AI PIPELINE TEST SUITE")
    logger.info("="*70)
    
    results = {}
    
    # Test 1: Imports
    import_results = test_imports()
    results['imports'] = all(import_results.get(m, False) for m in ['torch', 'numpy', 'soundfile', 'librosa'])
    
    # Test 2: Project modules
    module_results = test_project_modules()
    results['modules'] = all(module_results.values())
    
    # Only run further tests if basic imports work
    if not results['imports']:
        logger.error("\n✗ Basic imports failed. Please install missing dependencies.")
        logger.error("Run: pip install -r requirements.txt")
        return
    
    # Test 3: Stage 2 (LLM)
    results['stage_2'] = test_stage_2_llm()
    
    # Test 4: Stage 3 (Prosody)
    results['stage_3'] = test_stage_3_prosody()
    
    # Test 5: Stage 4 (TTS)
    results['stage_4'] = test_stage_4_tts()
    
    # Test 6: Full pipeline (only if individual stages pass)
    if results.get('stage_2') and results.get('stage_3') and results.get('stage_4'):
        results['full_pipeline'] = test_full_pipeline()
    else:
        logger.warning("\nSkipping full pipeline test due to individual stage failures.")
        results['full_pipeline'] = False
    
    # Summary
    logger.info("\n" + "="*70)
    logger.info("TEST SUMMARY")
    logger.info("="*70)
    
    test_names = {
        'imports': 'Basic Imports',
        'modules': 'Project Modules',
        'stage_2': 'Stage 2 (LLM)',
        'stage_3': 'Stage 3 (Prosody)',
        'stage_4': 'Stage 4 (TTS)',
        'full_pipeline': 'Full Pipeline Integration'
    }
    
    for key, name in test_names.items():
        status = "✓ PASSED" if results.get(key) else "✗ FAILED"
        logger.info(f"{name}: {status}")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    logger.info("="*70)
    logger.info(f"Total: {passed}/{total} tests passed")
    logger.info("="*70)
    
    if passed == total:
        logger.info("\n🎉 All tests passed! The conversational AI pipeline is working correctly.")
    else:
        logger.warning(f"\n⚠ {total - passed} test(s) failed. Please check the errors above.")

if __name__ == "__main__":
    main()
