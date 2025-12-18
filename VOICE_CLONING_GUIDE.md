# Voice Cloning Guide: How to Make It Speak with Your Voice

This guide will walk you through cloning your voice and making the system speak in it.

## ⚠️ Important Prerequisites

**Voice cloning requires Coqui TTS** - the `pyttsx3` fallback does NOT support voice cloning.

### Check Your Setup

1. **Install Coqui TTS** (if not already installed):
   ```bash
   # For Python 3.11 (recommended):
   pip install TTS>=0.22.0
   
   # Note: TTS may not work with Python 3.13
   # If you're on Python 3.13, consider using Python 3.11 with a virtual environment
   ```

2. **Verify TTS is available**:
   ```python
   python -c "from TTS.api import TTS; print('Coqui TTS is available!')"
   ```

If you get an error, Coqui TTS is not installed or not compatible with your Python version.

## 📋 Step-by-Step Process

### Step 1: Record Your Voice Samples

You need **30 seconds to 5 minutes** of your voice speaking clearly.

**Requirements:**
- ✅ Clear audio quality (minimal background noise)
- ✅ Consistent recording (same microphone/device)
- ✅ Natural speech (read text, have a conversation, etc.)
- ✅ Single speaker only (just your voice)
- ✅ WAV or MP3 format

**Tips for best results:**
- Record in a quiet environment
- Speak naturally and clearly
- Vary your intonation (not monotone)
- Include different types of sentences (questions, statements, exclamations)
- Use a good microphone if possible

**Example recording scenarios:**
- Read a short story or article
- Have a conversation with someone
- Record yourself reading different types of texts
- Use voice memo app on your phone

### Step 2: Organize Your Audio Files

Create a directory structure:

```bash
# Create directory for your voice samples
mkdir -p data/speakers/my_voice

# Copy your audio files there
# (Replace 'my_voice' with your preferred name)
```

**Example structure:**
```
data/speakers/my_voice/
  ├── recording1.wav
  ├── recording2.wav
  └── recording3.mp3
```

You can use any name - just remember it for the next steps!

### Step 3: Extract Speaker Embedding (Optional but Recommended)

This creates a reusable speaker profile:

```bash
python train_speaker.py --speaker_name my_voice --audio_dir data/speakers/my_voice/
```

**What this does:**
- Processes all your audio files
- Extracts speaker embeddings
- Averages them for robustness
- Saves to `outputs/embeddings/my_voice.npy`

**Note:** The system will also work without this step by using your original audio files directly.

### Step 4: Generate Speech with Your Voice

Now you can synthesize speech in your voice!

#### Option A: Using Speaker Name (Recommended)

```bash
python synthesize.py --speaker_name my_voice --text "Hello! This is a test of my cloned voice." --output my_output.wav
```

**Requirements:**
- Either: The embedding file exists (`outputs/embeddings/my_voice.npy`) from Step 3
- Or: Your audio files still exist in `data/speakers/my_voice/`

#### Option B: Using Reference Audio Directly

```bash
python synthesize.py --reference_audio data/speakers/my_voice/recording1.wav --text "Hello world!" --output output.wav
```

This uses a specific audio file as the voice reference.

### Step 5: Combine with Conversational AI (Advanced)

You can also integrate your voice with the conversational AI:

```python
from models.tts_model import TTSModel
from conversational_ai import ConversationalAI

# Initialize conversational AI
ai = ConversationalAI()

# Generate response with emotion
response_text, response_audio, emotion, prosody = ai.process_text_input("Hello!")

# But to use YOUR voice, you'd need to modify the TTS synthesis:
tts = TTSModel()
your_voice_audio = tts.synthesize(
    response_text,
    speaker_wav="data/speakers/my_voice/recording1.wav"  # Your voice reference
)
```

## 🎯 Quick Example Workflow

Here's a complete example from start to finish:

```bash
# 1. Create directory and add your recordings
mkdir -p data/speakers/febin
# Copy your audio files to data/speakers/febin/

# 2. Extract embedding (optional)
python train_speaker.py --speaker_name febin --audio_dir data/speakers/febin/

# 3. Generate speech with your voice
python synthesize.py --speaker_name febin --text "Hi, this is Febin speaking!" --output my_voice_output.wav

# 4. Play the output
# Windows: start my_voice_output.wav
# Mac: open my_voice_output.wav
# Linux: aplay my_voice_output.wav
```

## 🔧 Troubleshooting

### Problem: "No TTS backend available" or "Coqui TTS not available"

**Solution:** Install Coqui TTS:
```bash
pip install TTS>=0.22.0
```

**Note:** If you're on Python 3.13, Coqui TTS may not work. Use Python 3.11:
```bash
# Create Python 3.11 virtual environment
python3.11 -m venv venv311
source venv311/bin/activate  # Windows: venv311\Scripts\activate
pip install -r requirements.txt
pip install TTS>=0.22.0
```

### Problem: "Speaker embedding not found" or "No audio files found"

**Solution:** 
1. Make sure your audio files are in `data/speakers/YOUR_NAME/`
2. Check that files have extensions `.wav`, `.mp3`, or `.flac`
3. Or run `train_speaker.py` first to create the embedding

### Problem: Voice doesn't sound like me

**Possible causes:**
- Not enough audio data (need at least 30 seconds, preferably 2-5 minutes)
- Poor audio quality (background noise, low quality recording)
- Audio files are too different from each other (use consistent recording setup)
- The TTS model may need better voice cloning capabilities (try different TTS models)

**Solutions:**
- Record more audio samples
- Use higher quality recordings
- Try different TTS models (see model options below)

### Problem: Voice cloning works but quality is poor

**Solutions:**
- Record more samples (aim for 3-5 minutes total)
- Use better quality recordings
- Try a voice cloning-specific TTS model (see below)

## 🎛️ Advanced Options

### Using Different TTS Models

Some TTS models are better for voice cloning:

```bash
# Try XTTS v2 (better for voice cloning, but requires more setup)
python synthesize.py \
  --speaker_name my_voice \
  --text "Hello!" \
  --model "tts_models/multilingual/multi-dataset/xtts_v2" \
  --output output.wav
```

### Batch Processing

Generate multiple sentences at once:

```bash
# Create a text file with multiple sentences
echo "Sentence one. Sentence two. Sentence three." > text_input.txt

# Process it
python synthesize.py \
  --speaker_name my_voice \
  --text_file text_input.txt \
  --output batch_output.wav
```

## 📝 Best Practices

1. **Keep your original audio files**: The system needs them as reference
2. **Use consistent naming**: Use the same speaker name across all commands
3. **Record in good conditions**: Quiet environment, good microphone, clear speech
4. **Vary your recordings**: Include different emotions, speeds, and sentence types
5. **Test incrementally**: Start with short texts, then try longer ones

## ⚠️ Important Notes

1. **Consent**: Only clone voices you have permission to clone (including your own)
2. **Quality vs Speed**: More audio samples = better quality, but takes longer to process
3. **Model Limitations**: Voice cloning quality depends on the TTS model used
4. **Language**: Works best with English (model-dependent)

## 🎓 Understanding How It Works

1. **Speaker Encoder**: Analyzes your voice samples and creates a "fingerprint" (embedding)
2. **TTS Model**: Uses this fingerprint to modify its speech generation to match your voice
3. **Reference Audio**: The TTS model uses your original audio as a style reference

The more diverse and higher quality your recordings, the better the clone will sound!

---

**Ready to start?** Begin with Step 1: Record your voice samples! 🎤

