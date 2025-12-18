# Voice Cloning System - Neural Text-to-Speech

A college-project-grade Voice Cloning system that can learn a speaker's voice from short audio samples (30s-5 min) and generate speech for arbitrary input text in the learned voice.

## 🎯 Overview

This system implements a **3-stage neural pipeline** for voice cloning:

1. **Speaker Encoder**: Extracts speaker embeddings from input voice samples
2. **Text-to-Speech Acoustic Model**: Converts text to mel-spectrogram conditioned on speaker embeddings
3. **Neural Vocoder**: Converts mel-spectrogram to waveform audio

## 📁 Project Structure

```
voice_cloning/
├── models/
│   ├── __init__.py
│   ├── speaker_encoder.py      # Speaker embedding extraction
│   ├── tts_model.py            # Text-to-speech acoustic model
│   └── vocoder.py              # Neural vocoder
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
├── train_speaker.py            # CLI: Ingest voice samples
├── synthesize.py               # CLI: Generate speech from text
├── web_app.py                  # Streamlit web interface
├── run_web_app.py              # Launcher script for web app
└── requirements.txt

```

## 🏗️ Architecture

### 1. Speaker Encoder

- **Model**: ECAPA-TDNN (pre-trained)
- **Purpose**: Extracts fixed-length speaker embedding vectors from audio samples
- **Output**: 192-dimensional embedding vector
- **How it works**: 
  - Processes audio through convolutional layers and attention mechanisms
  - Aggregates temporal information into a single embedding
  - Captures speaker characteristics (timbre, pitch, accent)

### 2. Text-to-Speech Acoustic Model

- **Model**: Tacotron2 or VITS (pre-trained, fine-tuned with speaker embeddings)
- **Purpose**: Converts text to mel-spectrogram conditioned on speaker identity
- **Input**: Text tokens + Speaker embedding
- **Output**: Mel-spectrogram (time-frequency representation)
- **How it works**:
  - Encodes text into phoneme sequences
  - Decoder generates mel-spectrogram frames conditioned on speaker embedding
  - Uses attention mechanisms to align text and audio

### 3. Neural Vocoder

- **Model**: HiFi-GAN (pre-trained)
- **Purpose**: Converts mel-spectrogram to waveform
- **Input**: Mel-spectrogram
- **Output**: Raw audio waveform
- **How it works**:
  - Uses Generative Adversarial Network (GAN) architecture
  - Generator converts spectrogram to waveform
  - Multi-period discriminator ensures high-quality audio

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
   - Speaker Encoder: ECAPA-TDNN from SpeechBrain
   - TTS Model: Tacotron2/VITS from Coqui TTS
   - Vocoder: HiFi-GAN from Coqui TTS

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
- 🎤 **Upload & Train**: Upload audio files and train speaker voices (requires Coqui TTS)
- 🔊 **Synthesize**: Generate speech with a simple text input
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

## 🔬 How Voice Cloning Works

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

- ECAPA-TDNN: [SpeechBrain](https://speechbrain.github.io/)
- Tacotron2: [Shen et al., 2018](https://arxiv.org/abs/1712.05884)
- VITS: [Kim et al., 2021](https://arxiv.org/abs/2106.06103)
- HiFi-GAN: [Kong et al., 2020](https://arxiv.org/abs/2010.05646)
- Coqui TTS: [Coqui AI](https://github.com/coqui-ai/TTS)

## 📄 License

This project is for educational purposes. Check individual model licenses:
- SpeechBrain: Apache 2.0
- Coqui TTS: MPL 2.0

## 👤 Author

College Project - Machine Learning & Speech AI

---

**⚠️ REMEMBER: Always obtain consent and label AI-generated speech appropriately!**

