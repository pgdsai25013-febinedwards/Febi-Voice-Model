# Conversational AI Architecture - 4-Stage Pipeline

## System Overview

This conversational AI system implements a **4-stage neural pipeline** designed for natural, emotionally expressive dialogue. Each stage is **independent by design**, allowing for modular improvements and easy component swapping.

```
User Speech (Audio Input)
    ↓
┌─────────────────────────────────────────────────────┐
│ Stage 1: ASR (Automatic Speech Recognition)        │
│ - Converts speech audio to text                     │
│ - Models: Whisper, SpeechBrain, Wav2Vec2            │
│ - Output: Text transcription                        │
└─────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────┐
│ Stage 2: Conversational LLM                         │
│ - Generates contextual dialogue responses           │
│ - Detects emotions from text                        │
│ - Models: GPT-2, OpenAI API, Anthropic API         │
│ - Output: Response text + emotion label             │
└─────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────┐
│ Stage 3: Emotion/Prosody Conditioning              │
│ - Maps emotions to prosodic parameters              │
│ - Controls pitch, energy, speed, variance           │
│ - Output: Prosody parameter vector                  │
└─────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────┐
│ Stage 4: Neural Speech Generation (TTS)            │
│ - Synthesizes speech from text                      │
│ - Conditions on prosody parameters                  │
│ - Models: Tacotron2, VITS, HiFi-GAN vocoder        │
│ - Output: Natural, emotional speech audio           │
└─────────────────────────────────────────────────────┘
    ↓
Natural, Emotional Voice Output
```

## Stage 1: ASR (Automatic Speech Recognition)

### Purpose
Convert user's spoken input into text transcriptions. This is the entry point for speech-based interaction.

### Architecture

#### Option A: Whisper (OpenAI) - Recommended
- **Model**: Transformer-based encoder-decoder
- **Strengths**: 
  - State-of-the-art accuracy
  - Multilingual support (99+ languages)
  - Robust to noise and accents
  - Handles various speaking styles
- **How it works**:
  - Encoder processes audio into feature representations
  - Decoder generates text tokens autoregressively
  - Uses cross-attention to align audio and text
  - Trained on large-scale diverse audio-text pairs

#### Option B: SpeechBrain
- **Model**: CRDNN (Convolutional Recurrent DNN)
- **Strengths**:
  - Lightweight and fast
  - Good for real-time applications
  - Trained on CommonVoice dataset
- **How it works**:
  - Convolutional layers extract local features
  - Recurrent layers model temporal dependencies
  - Attention mechanism for sequence alignment

#### Option C: Wav2Vec2 (Facebook)
- **Model**: Self-supervised learning with transformers
- **Strengths**:
  - Learns representations from raw audio
  - Good with limited labeled data
- **How it works**:
  - Pre-trained on unlabeled audio (self-supervised)
  - Fine-tuned with CTC loss for transcription

### Technical Details

**Input Processing**:
- Audio resampled to 16 kHz (standard ASR rate)
- Normalized to [-1, 1] range
- VAD (Voice Activity Detection) for silence trimming

**Output Format**:
- Text string transcription
- Optional: confidence scores, timestamps, language detection

## Stage 2: Conversational LLM

### Purpose
Generate contextually appropriate dialogue responses and detect emotions from conversation history.

### Architecture

#### Option A: Local LLM (GPT-2)
- **Model**: Transformer-based causal language model
- **Strengths**:
  - Runs locally (privacy-preserving)
  - No API costs
  - Customizable
- **Limitations**:
  - Smaller context window
  - Less sophisticated than larger models
- **How it works**:
  - Maintains conversation history (last N turns)
  - Generates responses autoregressively
  - Uses temperature sampling for diversity

#### Option B: OpenAI API (GPT-3.5/4)
- **Model**: Large-scale transformer models
- **Strengths**:
  - Higher quality responses
  - Better understanding of context
  - More natural dialogue flow
- **Limitations**:
  - Requires API key and internet
  - Usage costs
- **How it works**:
  - Sends conversation history to API
  - Receives generated response
  - Maintains context across turns

#### Option C: Anthropic API (Claude)
- **Model**: Claude models
- **Strengths**:
  - Strong reasoning capabilities
  - Good safety features
- **Limitations**:
  - Requires API key
  - Usage costs

### Emotion Detection

**Method**: Emotion classification model
- Model: `j-hartmann/emotion-english-distilroberta-base`
- Input: Response text
- Output: Emotion label + confidence score
- Emotions: neutral, happy, sad, angry, excited, calm, surprised, worried, friendly, serious

**Integration**:
- Detects emotion from user input
- Detects emotion from generated response
- Maps emotions to prosodic features in Stage 3

### Conversation Management

**History Tracking**:
- Maintains list of conversation turns
- Format: `[{"role": "user/assistant", "content": "...", "emotion": "..."}]`
- Context window: Last 5-10 turns (configurable)

**Response Generation**:
- Builds prompt from conversation history
- Generates response with emotion awareness
- Updates conversation history

## Stage 3: Emotion/Prosody Conditioning

### Purpose
Convert detected emotions into prosodic parameters that control speech synthesis.

### Architecture

**Emotion → Prosody Mapping**:

Each emotion maps to prosodic parameters:
- **Pitch Shift** (in semitones): Controls fundamental frequency
  - Happy: +0.3 semitones (higher pitch)
  - Sad: -0.3 semitones (lower pitch)
  - Surprised: +0.5 semitones (much higher)
  
- **Energy Scale** (multiplier): Controls loudness/amplitude
  - Excited: 1.3x (louder)
  - Calm: 0.9x (quieter)
  - Angry: 1.4x (very loud)
  
- **Speed Factor** (multiplier): Controls speaking rate
  - Excited: 1.15x (faster)
  - Sad: 0.9x (slower)
  - Neutral: 1.0x (normal)
  
- **Pitch Variance** (0-1): Controls pitch variation (expressiveness)
  - Excited: 0.9 (high variation)
  - Neutral: 0.5 (moderate)
  - Sad: 0.3 (low variation)

**Intensity Scaling**:
- Emotion intensity (0.0 to 1.0) interpolates parameters
- Low intensity → closer to neutral
- High intensity → full emotional expression

**Implementation**:
```python
prosody_params = {
    'pitch_shift': float,      # Semitones
    'energy_scale': float,     # Multiplier
    'speed_factor': float,     # Multiplier
    'pitch_variance': float,   # 0-1
    'emotion': str,            # Label
    'intensity': float         # 0-1
}
```

### Future Improvements

- **Learned Prosody Models**: Train neural networks to predict prosody from emotion + text
- **Fine-grained Control**: Word-level or phrase-level prosody
- **Speaker Adaptation**: Adjust prosody parameters per speaker
- **Cultural Variations**: Different prosody mappings for different cultures

## Stage 4: Neural Speech Generation (TTS)

### Purpose
Synthesize natural, emotionally expressive speech from text conditioned on prosody parameters.

### Architecture

#### Option A: Tacotron2 (Coqui TTS)
- **Model**: Attention-based sequence-to-sequence
- **Components**:
  1. **Encoder**: Converts text tokens to hidden states
  2. **Attention**: Aligns text positions with audio frames
  3. **Decoder**: Generates mel-spectrogram frames autoregressively
  4. **Post-net**: Refines mel-spectrogram
  5. **Vocoder**: Converts mel-spectrogram to waveform (HiFi-GAN)

**Prosody Conditioning** (simplified):
- Post-processing applies prosody modifications:
  - Pitch shifting via librosa
  - Energy scaling (volume adjustment)
  - Speed modification (time stretching)

**Limitations**: Limited prosody control at model level (would require custom implementation)

#### Option B: VITS
- **Model**: End-to-end variational inference
- **Strengths**:
  - Faster inference
  - Higher quality
  - Better prosody modeling potential
- **Components**:
  1. Text encoder
  2. Posterior encoder (from mel-spectrogram)
  3. Prior encoder (from text)
  4. Decoder with normalizing flows
  5. Discriminator for adversarial training

#### Option C: pyttsx3 (Fallback)
- System TTS engine
- Basic functionality for demonstration
- No emotion/prosody control

### Prosody Application

**Current Implementation** (Post-processing):
1. Generate baseline speech with TTS
2. Apply prosody modifications:
   - Time stretching for speed
   - Amplitude scaling for energy
   - Pitch shifting (limited quality)

**Future Implementation** (Model-level):
- Condition TTS model directly on prosody embeddings
- Train with prosody annotations
- Better quality and naturalness

### Vocoder (HiFi-GAN)

**Purpose**: Convert mel-spectrogram to audio waveform

**Architecture**:
- Generator: Transposed convolutions with multi-receptive field fusion
- Discriminator: Multi-period discriminator (MPD) + multi-scale discriminator (MSD)
- Training: Adversarial + feature matching + mel-spectrogram loss

**Output**: High-quality audio at 22050 Hz

## Data Flow

### Complete Pipeline Example

```
1. User speaks: "I'm so excited about this project!"

2. ASR Stage:
   Input: Audio waveform
   Processing: Whisper encoder-decoder
   Output: "I'm so excited about this project!"

3. LLM Stage:
   Input: "I'm so excited about this project!" + conversation history
   Processing: GPT-2 generation + emotion detection
   Output: 
     - Text: "That's wonderful! It sounds like you're really passionate about it."
     - Emotion: "happy"
     - Confidence: 0.85

4. Prosody Conditioning:
   Input: emotion="happy", intensity=0.85
   Processing: Lookup prosody mapping
   Output:
     - pitch_shift: +0.3
     - energy_scale: 1.2
     - speed_factor: 1.1
     - pitch_variance: 0.8

5. TTS Stage:
   Input: Text + prosody parameters
   Processing: Tacotron2 synthesis + prosody post-processing
   Output: Audio waveform (higher pitch, faster, more energetic)
```

## Design Principles

### 1. Modularity
Each stage is independent and can be:
- Swapped with alternative models
- Improved independently
- Tested in isolation
- Reused in other systems

### 2. Explainability
- Clear intermediate outputs at each stage
- Emotion labels and confidence scores
- Prosody parameters are interpretable
- Logging at each pipeline step

### 3. Extensibility
- Easy to add new ASR models
- Easy to swap LLM backends
- Easy to extend emotion set
- Easy to improve prosody conditioning

### 4. Fallback Support
- Multiple model options per stage
- Graceful degradation (e.g., pyttsx3 fallback)
- Error handling at each stage

## Performance Considerations

### Latency
- **ASR**: ~200-500ms (depends on audio length)
- **LLM**: ~100-2000ms (depends on model size and API)
- **Prosody**: <1ms (rule-based lookup)
- **TTS**: ~500-2000ms (depends on text length and model)
- **Total**: ~1-5 seconds per turn

### Optimization Strategies
- Use smaller/faster models for real-time applications
- Batch processing where possible
- Caching frequently used components
- GPU acceleration for all stages

## Future Improvements

1. **Better Prosody Control**: Model-level prosody conditioning in TTS
2. **Real-time Streaming**: Streaming ASR and incremental TTS
3. **Multimodal Input**: Support for text, audio, and visual inputs
4. **Advanced Emotion Detection**: Use acoustic features from audio
5. **Personalization**: Adapt to user's speaking style and preferences
6. **Multilingual Support**: End-to-end multilingual conversation
7. **Fine-grained Prosody**: Word-level or phrase-level control
8. **Emotion Transfer**: Transfer emotion from user to response

---

For implementation details, see the code in `models/` directory.
