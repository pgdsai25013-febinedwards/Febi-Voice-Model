"""
Simplified test script for the Conversational AI Pipeline

Tests each stage with better error handling.
"""

import sys
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_dependencies():
    """Test if all required dependencies are installed."""
    logger.info("="*70)
    logger.info("TEST 1: Checking Dependencies")
    logger.info("="*70)
    
    required = {
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'soundfile': 'SoundFile',
        'librosa': 'Librosa',
    }
    
    optional = {
        'transformers': 'Transformers (for LLM)',
        'whisper': 'OpenAI Whisper (for ASR)',
        'pyttsx3': 'pyttsx3 (TTS fallback)',
    }
    
    all_ok = True
    
    for module, name in required.items():
        try:
            __import__(module)
            logger.info(f"✓ {name}")
        except ImportError:
            logger.error(f"✗ {name} - MISSING (required)")
            all_ok = False
    
    logger.info("\nOptional:")
    for module, name in optional.items():
        try:
            __import__(module)
            logger.info(f"✓ {name}")
        except ImportError:
            logger.warning(f"⚠ {name} - Not installed")
    
    return all_ok

def test_stage_2_llm():
    """Test Stage 2: Conversational LLM."""
    logger.info("\n" + "="*70)
    logger.info("TEST 2: Stage 2 - Conversational LLM")
    logger.info("="*70)
    
    try:
        # Check if transformers is available
        try:
            import transformers
        except ImportError:
            logger.error("✗ Transformers not installed - required for LLM")
            logger.info("Install with: pip install transformers")
            return False
        
        from models.conversational_llm import ConversationalLLM
        
        logger.info("Initializing LLM (may download models on first run)...")
        llm = ConversationalLLM(model_type="local")
        
        # Test conversation
        test_inputs = [
            "Hello! How are you today?",
            "I'm so excited about this project!",
        ]
        
        for text in test_inputs:
            logger.info(f"\nInput: '{text}'")
            response = llm.generate_response(text)
            logger.info(f"Response: {response['text']}")
            logger.info(f"Emotion: {response['emotion']}")
        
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
    logger.info("TEST 3: Stage 3 - Emotion/Prosody Conditioning")
    logger.info("="*70)
    
    try:
        from models.emotion_prosody import EmotionProsodyConditioner
        
        logger.info("Initializing Prosody Conditioner...")
        prosody = EmotionProsodyConditioner()
        
        # Test different emotions
        emotions = ['happy', 'sad', 'excited', 'neutral']
        
        for emotion in emotions:
            params = prosody.get_prosody_from_emotion(emotion, intensity=0.8)
            logger.info(f"\n{emotion.upper()}:")
            logger.info(f"  Pitch: {params['pitch_shift']:+.2f} semitones")
            logger.info(f"  Energy: {params['energy_scale']:.2f}x")
            logger.info(f"  Speed: {params['speed_factor']:.2f}x")
        
        logger.info("\n✓ Stage 3 (Prosody) - PASSED")
        return True
        
    except Exception as e:
        logger.error(f"✗ Stage 3 (Prosody) - FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_stage_4_tts_simple():
    """Test Stage 4: TTS with simple text."""
    logger.info("\n" + "="*70)
    logger.info("TEST 4: Stage 4 - TTS (Text-to-Speech)")
    logger.info("="*70)
    
    try:
        # Test pyttsx3 availability
        try:
            import pyttsx3
            logger.info("pyttsx3 is available")
        except ImportError:
            logger.error("✗ pyttsx3 not installed")
            logger.info("Install with: pip install pyttsx3")
            return False
        
        # Simple pyttsx3 test
        logger.info("\nTesting pyttsx3 directly...")
        engine = pyttsx3.init()
        
        # Get voices
        voices = engine.getProperty('voices')
        logger.info(f"Available voices: {len(voices)}")
        
        # Test synthesis to file
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            temp_path = temp_file.name
        
        test_text = "Hello, this is a test."
        logger.info(f"Synthesizing: '{test_text}'")
        
        engine.save_to_file(test_text, temp_path)
        engine.runAndWait()
        
        # Check if file was created
        if Path(temp_path).exists():
            size = Path(temp_path).stat().st_size
            logger.info(f"✓ Audio file created: {size} bytes")
            Path(temp_path).unlink()
            logger.info("\n✓ Stage 4 (TTS) - PASSED")
            return True
        else:
            logger.error("✗ Audio file was not created")
            return False
        
    except Exception as e:
        logger.error(f"✗ Stage 4 (TTS) - FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_integration_simple():
    """Test simple integration without full pipeline."""
    logger.info("\n" + "="*70)
    logger.info("TEST 5: Simple Integration Test")
    logger.info("="*70)
    
    try:
        # Test LLM + Prosody integration
        from models.conversational_llm import ConversationalLLM
        from models.emotion_prosody import EmotionProsodyConditioner
        
        logger.info("Testing LLM → Prosody flow...")
        
        llm = ConversationalLLM(model_type="local")
        prosody = EmotionProsodyConditioner()
        
        test_text = "I'm really excited about this!"
        logger.info(f"\nInput: '{test_text}'")
        
        # Get response
        response = llm.generate_response(test_text)
        logger.info(f"Response: {response['text']}")
        logger.info(f"Emotion: {response['emotion']}")
        
        # Get prosody
        params = prosody.get_prosody_from_emotion(
            response['emotion'],
            intensity=response.get('emotion_confidence', 0.8)
        )
        logger.info(f"Prosody: pitch={params['pitch_shift']:+.2f}, "
                   f"energy={params['energy_scale']:.2f}x, "
                   f"speed={params['speed_factor']:.2f}x")
        
        logger.info("\n✓ Integration Test - PASSED")
        return True
        
    except Exception as e:
        logger.error(f"✗ Integration Test - FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    logger.info("\n" + "="*70)
    logger.info("CONVERSATIONAL AI PIPELINE - SIMPLIFIED TEST SUITE")
    logger.info("="*70 + "\n")
    
    results = {}
    
    # Test 1: Dependencies
    results['dependencies'] = test_dependencies()
    
    if not results['dependencies']:
        logger.error("\n✗ Missing required dependencies. Please install them first.")
        logger.info("Run: pip install torch numpy soundfile librosa")
        return
    
    # Test 2: Stage 2 (LLM)
    results['stage_2'] = test_stage_2_llm()
    
    # Test 3: Stage 3 (Prosody)
    results['stage_3'] = test_stage_3_prosody()
    
    # Test 4: Stage 4 (TTS)
    results['stage_4'] = test_stage_4_tts_simple()
    
    # Test 5: Simple integration
    if results.get('stage_2') and results.get('stage_3'):
        results['integration'] = test_integration_simple()
    else:
        logger.warning("\nSkipping integration test due to stage failures.")
        results['integration'] = False
    
    # Summary
    logger.info("\n" + "="*70)
    logger.info("TEST SUMMARY")
    logger.info("="*70)
    
    test_names = {
        'dependencies': 'Dependencies',
        'stage_2': 'Stage 2 (LLM)',
        'stage_3': 'Stage 3 (Prosody)',
        'stage_4': 'Stage 4 (TTS)',
        'integration': 'Integration'
    }
    
    for key, name in test_names.items():
        if key in results:
            status = "✓ PASSED" if results[key] else "✗ FAILED"
            logger.info(f"{name}: {status}")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    logger.info("="*70)
    logger.info(f"Total: {passed}/{total} tests passed")
    logger.info("="*70)
    
    if passed == total:
        logger.info("\n🎉 All tests passed!")
    else:
        logger.warning(f"\n⚠ {total - passed} test(s) failed.")
        
        # Provide recommendations
        logger.info("\nRecommendations:")
        if not results.get('stage_2'):
            logger.info("- Install transformers: pip install transformers")
        if not results.get('stage_4'):
            logger.info("- Check pyttsx3 installation: pip install pyttsx3")

if __name__ == "__main__":
    main()
