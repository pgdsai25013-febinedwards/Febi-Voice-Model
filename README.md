# Conversational AI with Voice Cloning

A **Conversational AI System** that learns your voice and responds naturally in conversation. The system combines emotional intelligence, voice cloning, and real-time dialogue to create an AI agent that speaks in your voice.

## 🎯 Overview

This system implements a **4-stage neural pipeline** for conversational AI with personalized voice responses:

1. **ASR (Speech-to-Text)**: Converts user speech audio to text transcriptions
2. **Conversational LLM**: Generates contextually appropriate responses with emotion detection
3. **Emotion/Prosody Conditioning**: Maps detected emotions to prosodic parameters (pitch, energy, speed)
4. **Voice Cloning (TTS)**: Synthesizes natural speech in the user's trained voice with emotional prosody

## 🎤 Key Features

- **🤖 Conversational AI**: Natural dialogue with emotion detection and contextual responses
- **🎭 Voice Cloning**: AI responses synthesized in your trained voice
- **💬 Real-time Conversation**: Interactive chat interface with conversation memory
- **🎵 Emotional Prosody**: Speech synthesis with appropriate emotional expression
- **🔒 Privacy-Focused**: Local processing with consent requirements

## 📁 Project Structure

```
voice_cloning/
├── models/
│   ├── __init__.py
│   ├── asr_model.py            # Stage 1: Speech-to-Text (ASR)
│   ├── conversational_llm.py   # Stage 2: Conversational LLM + Emotion Detection
│   ├── emotion_prosody.py      # Stage 3: Emotion/Prosody Conditioning
│   ├── tts_model.py            # Stage 4: Text-to-Speech (TTS)
│   ├── speaker_encoder.py      # Optional: Speaker embedding extraction (for voice cloning)
│   └── vocoder.py              # Optional: Neural vocoder (integrated in TTS)
├── utils/
│   ├── __init__.py
│   ├── audio_processing.py     # Audio preprocessing utilities
│   ├── evaluation.py           # Quality evaluation metrics
│   └── text_processing.py      # Text normalization and phonemization
├── data/
│   └── speakers/               # Store speaker audio samples
├── outputs/
│   ├── embeddings/             # Stored speaker embeddings
│   └── audio/                  # Generated audio files
├── conversational_ai.py        # Main: 4-stage conversational AI pipeline
├── train_speaker.py            # Optional: Extract speaker embeddings (voice cloning)
├── synthesize.py               # Optional: Generate speech from text (voice cloning)
├── web_app.py                  # Streamlit web interface
├── run_web_app.py              # Launcher script for web app
└── requirements.txt

```

## 🏗️ Architecture

The system follows a **4-stage pipeline** where each stage is independent and can be improved/modified separately:

```
User Speech (Audio)
    ↓
[Stage 1] ASR (Speech-to-Text)
    ↓
[Stage 2] Conversational LLM (Dialogue + Emotion Detection)
    ↓
[Stage 3] Emotion/Prosody Conditioning
    ↓
[Stage 4] Neural Speech Generation (TTS)
    ↓
Natural, Emotional Voice Output
```

### Stage 1: ASR (Speech-to-Text)

- **Models**: Whisper, SpeechBrain, or Wav2Vec2 (pre-trained)
- **Purpose**: Converts user's spoken input to text transcriptions
- **Output**: Text transcription
- **How it works**:
  - Processes audio through encoder-decoder architecture
  - Uses attention mechanisms to align audio features with text tokens
  - Supports multiple languages and accents
  - Handles various audio quality conditions

### Stage 2: Conversational LLM

- **Models**: GPT-2 (local), OpenAI API, or Anthropic API
- **Purpose**: Generates contextually appropriate responses and detects emotions
- **Input**: User text + conversation history
- **Output**: Response text + detected emotion label + emotion confidence
- **How it works**:
  - Maintains conversation history for context
  - Generates natural dialogue responses
  - Detects emotions from text using classification models
  - Provides emotion labels and confidence scores

### Stage 3: Emotion/Prosody Conditioning

- **Model**: Rule-based + learned mappings (can be replaced with learned models)
- **Purpose**: Converts emotions to prosodic parameters for speech synthesis
- **Input**: Emotion label + intensity
- **Output**: Prosodic parameters (pitch shift, energy scale, speed factor, pitch variance)
- **How it works**:
  - Maps emotion labels to prosodic feature vectors
  - Controls pitch (happy = higher, sad = lower)
  - Controls energy/loudness (excited = higher, calm = lower)
  - Controls speaking rate (excited = faster, sad = slower)
  - Adjusts parameters based on emotion intensity

### Stage 4: Neural Speech Generation (TTS)

- **Models**: Tacotron2, VITS, or pyttsx3 (fallback)
- **Purpose**: Synthesizes natural speech with emotional prosody
- **Input**: Text + prosody parameters
- **Output**: Audio waveform with emotional expression
- **How it works**:
  - Encodes text into hidden representations
  - Generates mel-spectrogram conditioned on prosody parameters
  - Converts mel-spectrogram to audio waveform using vocoder
  - Applies post-processing for pitch, energy, and speed control

## 📦 Installation

1. **Clone or download this repository**

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download pre-trained models** (handled automatically on first run):
   - ASR: Whisper (OpenAI) or SpeechBrain
   - LLM: GPT-2 (transformers) or API models
   - Emotion Detection: DistilRoBERTa-based emotion classifier
   - TTS: Tacotron2/VITS from Coqui TTS (optional, falls back to pyttsx3)

## ⚡ Quick Start

1. **Prepare audio samples** (30s-5min of clean speech):
   ```bash
   # Create directory and add audio files
   mkdir -p data/speakers/my_speaker
   # Copy your audio files (.wav, .mp3) to data/speakers/my_speaker/
   ```

2. **Extract speaker embedding**:
   ```bash
   python train_speaker.py --speaker_name my_speaker --audio_dir data/speakers/my_speaker/
   ```

3. **Synthesize speech**:
   ```bash
   python synthesize.py --speaker_name my_speaker --text "Hello, this is a test of voice cloning." --output output.wav
   ```

That's it! The system will generate speech in the cloned voice.

## 🌐 Web App Interface

For an easier experience, use the web interface instead of command line:

1. **Install Streamlit** (included in requirements.txt):
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the web app**:
   ```bash
   # Option 1: Direct streamlit command
   streamlit run web_app.py
   
   # Option 2: Use the launcher script
   python run_web_app.py
   ```

3. **Open your browser** to `http://localhost:8501`

The web app provides:
- 🎤 **Train Speaker**: Upload audio files and train personalized voice models
- 🔊 **Synthesize Speech**: Test voice cloning with custom text input
- 🤖 **Conversational AI**: Interactive chat where AI responds in your voice
- ▶️ **Audio Playback**: Listen to generated speech directly
- 📥 **Download**: Save synthesized audio files

### TTS Backend Compatibility

**Current Setup (Python 3.13):**
- Uses `pyttsx3` fallback for basic TTS functionality
- ✅ Text-to-speech generation works
- ❌ Voice cloning not available
- ❌ Speaker training not available

**For Full Functionality (Recommended):**
- Use Python 3.11 with Coqui TTS (XTTS v2)
- ✅ Voice cloning with XTTS v2
- ✅ Speaker training and embedding extraction
- ✅ Multiple TTS model options

To enable full voice cloning features, switch to Python 3.11 and install Coqui TTS.

## 🚀 Usage

### Conversational AI (Recommended)

The main functionality is the **4-stage conversational AI pipeline**:

#### Interactive Mode
```bash
python conversational_ai.py --interactive
```

#### Single Input (Text)
```bash
python conversational_ai.py --text "Hello! How are you?" --output response.wav
```

#### Single Input (Audio)
```bash
python conversational_ai.py --audio user_speech.wav --output response.wav
```

The system will:
1. Transcribe speech (if audio input)
2. Generate contextual response with emotion detection
3. Convert emotion to prosody parameters
4. Synthesize emotional speech output

### Voice Cloning (Your Voice)

**Yes, the system can speak with YOUR voice!** 🎤

See **[VOICE_CLONING_GUIDE.md](VOICE_CLONING_GUIDE.md)** for complete instructions.

**Quick Start:**
```bash
# 1. Record 30s-5min of your voice, save to data/speakers/my_voice/
# 2. Extract embedding (optional)
python train_speaker.py --speaker_name my_voice --audio_dir data/speakers/my_voice/

# 3. Generate speech with your voice
python synthesize.py --speaker_name my_voice --text "Hello, this is my voice!" --output output.wav
```

**⚠️ Important:** Voice cloning requires **Coqui TTS** (not the pyttsx3 fallback). See the guide for setup instructions.

### Voice Cloning Details

### Step 1: Prepare Voice Samples

Collect **30 seconds to 5 minutes** of clean audio from the target speaker:
- Single speaker only
- Clear audio (minimal background noise)
- Consistent recording quality
- WAV format (recommended) or MP3

Place audio files in `data/speakers/{speaker_name}/` directory.

Example structure:
```
data/speakers/john_doe/
  ├── sample1.wav
  ├── sample2.wav
  └── sample3.wav
```

### Step 2: Extract Speaker Embedding

```bash
python train_speaker.py --speaker_name john_doe --audio_dir data/speakers/john_doe/
```

This will:
- Process all audio files in the directory
- Extract speaker embeddings
- Average embeddings across all samples
- Save the speaker embedding to `outputs/embeddings/john_doe.npy`

### Step 3: Synthesize Speech

```bash
python synthesize.py --speaker_name john_doe --text "Hello, this is a test of the voice cloning system." --output output.wav
```

Options:
- `--speaker_name`: Name of the speaker (must have been processed in Step 2)
- `--text`: Text to synthesize
- `--output`: Output audio file path
- `--speed`: Speech speed multiplier (default: 1.0)

## 📊 Evaluation Metrics

### Mean Opinion Score (MOS)
- Subjective quality measure (1-5 scale)
- Evaluates naturalness and quality
- Typically 3.5-4.5 for modern systems

### Speaker Similarity
- Cosine similarity between embeddings
- Measures how well cloned voice matches original
- Values close to 1.0 indicate high similarity

### Intelligibility
- Word Error Rate (WER) from ASR transcription
- Measures how understandable the speech is
- Lower WER = better intelligibility

The system logs inference steps and intermediate results for analysis.

## ⚠️ Ethics & Safety

### Important Disclaimers

**This system is for educational and research purposes only.**

1. **Consent**: Always obtain explicit written consent before cloning someone's voice
2. **Labeling**: All AI-generated speech must be clearly labeled
3. **Legal Compliance**: Respect privacy laws and regulations in your jurisdiction
4. **Misuse Prevention**: Do not use for:
   - Impersonation without consent
   - Fraud or deception
   - Creating misleading content
   - Violating privacy rights

### Consent Template

Before using this system, ensure you have consent documentation that includes:
- Purpose of voice cloning
- How the data will be used
- Storage and deletion policies
- Rights to withdraw consent

## 🔬 How the System Works

### Conversational AI Pipeline

1. **Speech Understanding (ASR)**:
   - Converts user's spoken input to text
   - Uses state-of-the-art ASR models (Whisper, SpeechBrain)
   - Handles various accents and audio quality

2. **Dialogue Generation (LLM)**:
   - Maintains conversation history for context
   - Generates natural, contextual responses
   - Detects emotions from text (happy, sad, excited, etc.)

3. **Prosody Conditioning**:
   - Maps detected emotions to prosodic parameters
   - Controls pitch (higher for happy, lower for sad)
   - Controls energy/loudness and speaking rate
   - Adjusts based on emotion intensity

4. **Emotional Speech Synthesis**:
   - Generates speech with natural prosody
   - Expresses emotions through pitch, energy, and speed
   - Creates natural conversational flow

### Voice Cloning (Optional Feature)

1. **Speaker Representation Learning**:
   - Speaker encoder learns to map audio to a fixed-dimensional space
   - Similar voices map to nearby points in embedding space
   - Encoder trained on thousands of speakers to generalize

2. **Conditional Generation**:
   - TTS model conditions on speaker embedding
   - Embedding influences acoustic features (pitch, timbre, prosody)
   - Allows generation in target speaker's voice

3. **Transfer Learning**:
   - All models pre-trained on large datasets
   - Fine-tuning adapts to target speaker with minimal data
   - Enables few-shot voice cloning (30s-5min samples)

## 📝 Data Requirements

### Input Audio Specifications:
- **Duration**: 30 seconds to 5 minutes total
- **Format**: WAV (16kHz, 16-bit, mono) recommended
- **Quality**: Clear speech, minimal noise
- **Content**: Natural speech (read text, conversational)
- **Language**: Matches TTS model language (English default)

### Text Requirements:
- Standard text (sentences, paragraphs)
- Text normalization handled automatically
- Supports common punctuation
- Length: Any length (automatically segmented)

## 🔧 Limitations

1. **Quality**: Output quality depends on input audio quality
2. **Language**: Limited to languages supported by pre-trained models
3. **Emotional Range**: May not capture full emotional expressiveness
4. **Accent**: Works best with accents similar to training data
5. **Computational Requirements**: Requires GPU for real-time synthesis
6. **Data Requirements**: Needs 30s-5min of clean audio minimum
7. **Generalization**: May not work well for very different voices/accents

## 🛠️ Technical Details

### Pre-trained Models Used:

**Conversational AI Pipeline:**
- **ASR**: Whisper (OpenAI), SpeechBrain, or Wav2Vec2
- **LLM**: GPT-2 (local) or API models (OpenAI, Anthropic)
- **Emotion Detection**: DistilRoBERTa-based classifier
- **TTS**: Tacotron2/VITS (Coqui TTS) or pyttsx3 (fallback)

**Voice Cloning (Optional):**
- **Speaker Encoder**: ECAPA-TDNN (SpeechBrain)
- **TTS Model**: Tacotron2 (Coqui TTS) or VITS
- **Vocoder**: HiFi-GAN (Coqui TTS)

### Audio Processing:
- Resampling to 22050 Hz
- Normalization to [-1, 1] range
- VAD (Voice Activity Detection) for trimming silence

### Text Processing:
- Text normalization (numbers, abbreviations)
- Phonemization for better pronunciation
- Tokenization for model input

## 📚 References

**ASR Models:**
- Whisper: [Radford et al., 2022](https://arxiv.org/abs/2212.04356)
- SpeechBrain: [Ravanelli et al., 2021](https://arxiv.org/abs/2106.04624)

**Language Models:**
- GPT-2: [Radford et al., 2019](https://arxiv.org/abs/1909.05858)

**TTS Models:**
- Tacotron2: [Shen et al., 2018](https://arxiv.org/abs/1712.05884)
- VITS: [Kim et al., 2021](https://arxiv.org/abs/2106.06103)
- HiFi-GAN: [Kong et al., 2020](https://arxiv.org/abs/2010.05646)

**Libraries:**
- SpeechBrain: [speechbrain.github.io](https://speechbrain.github.io/)
- Coqui TTS: [github.com/coqui-ai/TTS](https://github.com/coqui-ai/TTS)

## 📄 License

This project is for educational purposes. Check individual model licenses:
- SpeechBrain: Apache 2.0
- Coqui TTS: MPL 2.0

## 👤 Author

College Project - Machine Learning & Speech AI

---

**⚠️ REMEMBER: Always obtain consent and label AI-generated speech appropriately!**

