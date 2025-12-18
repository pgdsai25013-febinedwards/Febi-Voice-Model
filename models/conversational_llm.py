"""
Conversational LLM Module with Emotion Detection

Generates natural dialogue responses with emotion understanding.
This is Stage 2 of the conversational AI pipeline.
"""

import torch
import numpy as np
from typing import Optional, List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class ConversationalLLM:
    """
    Conversational Language Model with emotion understanding.
    
    Generates contextually appropriate responses and detects emotions
    from conversation history. Supports multiple backends:
    - Local LLMs (via transformers)
    - API-based models (OpenAI, Anthropic)
    - Emotion detection models
    
    Attributes:
        model: Language model for dialogue generation
        emotion_model: Model for emotion detection
        device: Computation device (CPU or GPU)
        conversation_history: List of conversation turns
    """
    
    # Emotion categories for prosody conditioning
    EMOTIONS = [
        "neutral", "happy", "sad", "angry", "excited", 
        "calm", "surprised", "worried", "friendly", "serious"
    ]
    
    def __init__(self, model_type: str = "local", model_name: str = "gpt2",
                 device: Optional[str] = None, use_emotion: bool = True):
        """
        Initialize conversational LLM.
        
        Args:
            model_type: Type of model ("local", "openai", "anthropic")
            model_name: Model identifier (e.g., "gpt2", "gpt-3.5-turbo")
            device: Device to run on
            use_emotion: Whether to use emotion detection
        """
        # Auto-detect device if not specified
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.device = device
        self.model_type = model_type
        self.model_name = model_name
        self.use_emotion = use_emotion
        self.conversation_history: List[Dict] = []
        
        logger.info(f"Initializing Conversational LLM ({model_type}, {model_name}) on device: {device}")
        
        try:
            if model_type == "local":
                self._init_local_model(model_name)
            elif model_type == "openai":
                self._init_openai(model_name)
            elif model_type == "anthropic":
                self._init_anthropic(model_name)
            else:
                raise ValueError(f"Unsupported LLM type: {model_type}")
            
            if use_emotion:
                self._init_emotion_detector()
            
            logger.info("Conversational LLM loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load LLM: {e}")
            raise
    
    def _init_local_model(self, model_name: str):
        """Initialize local transformer model."""
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            
            # Use smaller models for demo (gpt2, distilgpt2)
            # For production, use larger models or quantized versions
            if model_name in ["gpt2", "distilgpt2"]:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForCausalLM.from_pretrained(model_name)
                self.model.to(self.device)
                self.model.eval()
                
                # Add pad token if missing
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                    
                logger.info(f"Local model {model_name} loaded")
            else:
                logger.warning(f"Model {model_name} may be large. Consider using gpt2 or distilgpt2")
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForCausalLM.from_pretrained(model_name)
                self.model.to(self.device)
                self.model.eval()
        except ImportError:
            logger.warning("transformers not available, using simple fallback")
            self.model = None
            self.tokenizer = None
    
    def _init_openai(self, model_name: str):
        """Initialize OpenAI API client."""
        try:
            import openai
            self.client = openai
            self.api_key = None  # Should be set via environment variable
            logger.info(f"OpenAI client initialized for {model_name}")
        except ImportError:
            logger.warning("openai package not available")
            self.client = None
    
    def _init_anthropic(self, model_name: str):
        """Initialize Anthropic API client."""
        try:
            import anthropic
            self.client = anthropic.Anthropic()
            logger.info(f"Anthropic client initialized for {model_name}")
        except ImportError:
            logger.warning("anthropic package not available")
            self.client = None
    
    def _init_emotion_detector(self):
        """Initialize emotion detection model."""
        try:
            from transformers import pipeline
            # Use a simple emotion classification model
            self.emotion_classifier = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                device=0 if self.device == "cuda" else -1
            )
            logger.info("Emotion detector loaded successfully")
        except Exception as e:
            logger.warning(f"Emotion detector not available: {e}")
            self.emotion_classifier = None
    
    def detect_emotion(self, text: str) -> Tuple[str, float]:
        """
        Detect emotion from text.
        
        Args:
            text: Input text
        
        Returns:
            Tuple of (emotion_label, confidence_score)
        """
        if not self.use_emotion or self.emotion_classifier is None:
            return ("neutral", 0.5)
        
        try:
            result = self.emotion_classifier(text)[0]
            emotion = result['label'].lower()
            confidence = result['score']
            
            # Map to our emotion set
            emotion_map = {
                'joy': 'happy',
                'sadness': 'sad',
                'anger': 'angry',
                'fear': 'worried',
                'surprise': 'surprised',
                'neutral': 'neutral'
            }
            emotion = emotion_map.get(emotion, 'neutral')
            
            logger.debug(f"Detected emotion: {emotion} (confidence: {confidence:.2f})")
            return (emotion, confidence)
        except Exception as e:
            logger.warning(f"Emotion detection failed: {e}")
            return ("neutral", 0.5)
    
    def generate_response(self, user_input: str, context: Optional[List[Dict]] = None) -> Dict:
        """
        Generate conversational response.
        
        Args:
            user_input: User's input text
            context: Optional conversation history
        
        Returns:
            Dictionary with:
            - text: Generated response text
            - emotion: Detected/selected emotion
            - emotion_confidence: Confidence score
            - prosody_hints: Prosody control hints
        """
        # Update conversation history
        if context is None:
            context = self.conversation_history
        
        # Detect emotion from user input
        user_emotion, emotion_conf = self.detect_emotion(user_input)
        
        # Generate response
        if self.model_type == "local" and self.model is not None:
            response_text = self._generate_local(user_input, context)
        elif self.model_type == "openai" and self.client is not None:
            response_text = self._generate_openai(user_input, context)
        elif self.model_type == "anthropic" and self.client is not None:
            response_text = self._generate_anthropic(user_input, context)
        else:
            # Fallback: simple template-based response
            response_text = self._generate_fallback(user_input)
        
        # Detect emotion in response
        response_emotion, response_conf = self.detect_emotion(response_text)
        
        # Determine prosody hints
        prosody_hints = self._generate_prosody_hints(response_emotion, response_text)
        
        # Update history
        self.conversation_history.append({
            "role": "user",
            "content": user_input,
            "emotion": user_emotion
        })
        self.conversation_history.append({
            "role": "assistant",
            "content": response_text,
            "emotion": response_emotion
        })
        
        result = {
            "text": response_text,
            "emotion": response_emotion,
            "emotion_confidence": response_conf,
            "prosody_hints": prosody_hints,
            "user_emotion": user_emotion
        }
        
        logger.info(f"Generated response (emotion: {response_emotion}): {response_text[:100]}...")
        return result
    
    def _generate_local(self, user_input: str, context: List[Dict]) -> str:
        """Generate response using local model."""
        # Build prompt from context
        prompt = self._build_prompt(user_input, context)
        
        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract response (remove prompt)
        response = generated_text[len(prompt):].strip()
        return response
    
    def _generate_openai(self, user_input: str, context: List[Dict]) -> str:
        """Generate response using OpenAI API."""
        # Convert context to OpenAI format
        messages = []
        for turn in context[-5:]:  # Last 5 turns
            messages.append({
                "role": turn["role"],
                "content": turn["content"]
            })
        messages.append({"role": "user", "content": user_input})
        
        response = self.client.ChatCompletion.create(
            model=self.model_name,
            messages=messages,
            temperature=0.7,
            max_tokens=200
        )
        
        return response.choices[0].message.content.strip()
    
    def _generate_anthropic(self, user_input: str, context: List[Dict]) -> str:
        """Generate response using Anthropic API."""
        # Build message history
        messages = []
        for turn in context[-5:]:
            messages.append({
                "role": turn["role"],
                "content": turn["content"]
            })
        messages.append({"role": "user", "content": user_input})
        
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=200,
            messages=messages
        )
        
        return response.content[0].text.strip()
    
    def _generate_fallback(self, user_input: str) -> str:
        """Generate simple fallback response."""
        responses = [
            "That's interesting! Tell me more.",
            "I understand. How does that make you feel?",
            "Thanks for sharing that with me.",
            "I see. What else would you like to discuss?",
            "That's a good point. Can you elaborate?"
        ]
        import random
        return random.choice(responses)
    
    def _build_prompt(self, user_input: str, context: List[Dict]) -> str:
        """Build prompt from context."""
        prompt = "You are a helpful, friendly assistant.\n\n"
        
        for turn in context[-3:]:  # Last 3 turns for context
            role = "Human" if turn["role"] == "user" else "Assistant"
            prompt += f"{role}: {turn['content']}\n"
        
        prompt += f"Human: {user_input}\nAssistant:"
        return prompt
    
    def _generate_prosody_hints(self, emotion: str, text: str) -> Dict:
        """
        Generate prosody control hints from emotion and text.
        
        Returns dictionary with:
        - pitch_range: (min, max) pitch multiplier
        - speech_rate: Speech speed multiplier
        - energy: Energy level (0-1)
        - pause_pattern: Suggested pause pattern
        """
        # Emotion-based prosody mappings
        prosody_map = {
            "happy": {"pitch_range": (1.1, 1.3), "speech_rate": 1.15, "energy": 0.8},
            "sad": {"pitch_range": (0.85, 0.95), "speech_rate": 0.85, "energy": 0.5},
            "angry": {"pitch_range": (1.0, 1.2), "speech_rate": 1.1, "energy": 0.9},
            "excited": {"pitch_range": (1.2, 1.4), "speech_rate": 1.25, "energy": 0.95},
            "calm": {"pitch_range": (0.9, 1.0), "speech_rate": 0.9, "energy": 0.6},
            "surprised": {"pitch_range": (1.3, 1.5), "speech_rate": 1.2, "energy": 0.85},
            "worried": {"pitch_range": (0.95, 1.05), "speech_rate": 0.9, "energy": 0.55},
            "friendly": {"pitch_range": (1.05, 1.15), "speech_rate": 1.0, "energy": 0.7},
            "serious": {"pitch_range": (0.9, 1.0), "speech_rate": 0.95, "energy": 0.65},
            "neutral": {"pitch_range": (1.0, 1.1), "speech_rate": 1.0, "energy": 0.7}
        }
        
        prosody = prosody_map.get(emotion, prosody_map["neutral"])
        
        # Add pause pattern based on punctuation
        pauses = []
        sentences = text.split('.')
        for i, sentence in enumerate(sentences[:-1]):
            if sentence.strip():
                pauses.append({"position": len(' '.join(sentences[:i+1])), "duration": 0.3})
        
        prosody["pause_pattern"] = pauses
        
        return prosody
    
    def reset_conversation(self):
        """Reset conversation history."""
        self.conversation_history = []
        logger.info("Conversation history reset")

