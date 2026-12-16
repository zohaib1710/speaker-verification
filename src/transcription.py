"""
Speech-to-text transcription using Faster-Whisper.

Provides real-time transcription with speaker labels.
Optimized for CPU with noise reduction and silence skipping.
"""

import numpy as np
from typing import Optional, Tuple
import sys
sys.path.insert(0, '.')
from config import SAMPLE_RATE

# Import noise reduction
try:
    import noisereduce as nr
    NOISE_REDUCE_AVAILABLE = True
except ImportError:
    NOISE_REDUCE_AVAILABLE = False
    print("Warning: noisereduce not installed. Noise reduction disabled.")


def reduce_noise(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Apply noise reduction to audio."""
    if not NOISE_REDUCE_AVAILABLE:
        return audio
    try:
        # Use stationary noise reduction (faster)
        reduced = nr.reduce_noise(
            y=audio, 
            sr=sample_rate,
            stationary=True,
            prop_decrease=0.75
        )
        return reduced.astype(np.float32)
    except Exception:
        return audio


def detect_speech_energy(audio: np.ndarray, threshold: float = 0.01) -> bool:
    """Check if audio contains speech based on energy level."""
    rms = np.sqrt(np.mean(audio ** 2))
    return rms > threshold


class Transcriber:
    """Transcribe audio using Faster-Whisper."""
    
    def __init__(self, model_size: str = "base", device: str = "cpu", 
                 compute_type: str = "int8", language: str = "en"):
        """
        Initialize the Whisper transcription model.
        
        Args:
            model_size: Model size - "tiny", "base", "small", "medium", "large-v3"
                       Also supports distil models: "distil-medium.en", "distil-large-v3"
            device: "cpu" or "cuda"
            compute_type: "int8" (fastest), "float16" (GPU), "float32" (most accurate)
            language: Language code, e.g., "en", "es", "fr", or None for auto-detect
        """
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.model = None
        self._model_loaded = False
        self.use_noise_reduction = True
        self.skip_silence = True
        self.silence_threshold = 0.01
        
    def _load_model(self) -> None:
        """Load the Whisper model (lazy loading)."""
        if self._model_loaded:
            return
            
        print(f"Loading Whisper model: {self.model_size}...")
        try:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type
            )
            self._model_loaded = True
            print(f"✓ Whisper model loaded ({self.model_size})")
        except Exception as e:
            print(f"Error loading Whisper model: {e}")
            raise
            
    def transcribe(self, audio: np.ndarray, 
                   sample_rate: int = SAMPLE_RATE) -> Tuple[str, float]:
        """
        Transcribe audio to text.
        
        Args:
            audio: Audio signal as numpy array (mono, float32)
            sample_rate: Sample rate of the audio
            
        Returns:
            Tuple of (transcribed_text, confidence)
        """
        if not self._model_loaded:
            self._load_model()
            
        if audio.size == 0:
            return "", 0.0
            
        # Ensure audio is float32 and normalized
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        
        # Normalize if needed
        max_val = np.abs(audio).max()
        if max_val > 1.0:
            audio = audio / max_val
        
        # Skip silence - fast check before expensive transcription
        if self.skip_silence and not detect_speech_energy(audio, self.silence_threshold):
            return "", 0.0
        
        # Apply noise reduction
        if self.use_noise_reduction:
            audio = reduce_noise(audio, sample_rate)
            
        try:
            # Transcribe with optimized CPU settings
            segments, info = self.model.transcribe(
                audio,
                language=self.language,
                beam_size=3,  # Reduced for faster CPU performance
                best_of=3,  # Reduced for speed
                patience=1.0,
                temperature=0.0,  # Greedy decoding (faster + more accurate)
                compression_ratio_threshold=2.4,
                condition_on_previous_text=False,  # Faster, each chunk independent
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=300,
                    speech_pad_ms=200,
                    threshold=0.5  # Speech detection threshold
                )
            )
            
            # Collect text from segments
            text_parts = []
            total_prob = 0.0
            segment_count = 0
            
            for segment in segments:
                text_parts.append(segment.text.strip())
                # Use no_speech_prob as confidence indicator (lower = more confident it's speech)
                if hasattr(segment, 'no_speech_prob'):
                    total_prob += (1.0 - segment.no_speech_prob)
                else:
                    total_prob += 0.8  # Default confidence
                segment_count += 1
                
            text = " ".join(text_parts).strip()
            
            # Calculate average confidence
            if segment_count > 0:
                confidence = total_prob / segment_count
            else:
                confidence = 0.0
                
            return text, confidence
            
        except Exception as e:
            print(f"Transcription error: {e}")
            return "", 0.0
            
    def transcribe_with_timestamps(self, audio: np.ndarray,
                                    sample_rate: int = SAMPLE_RATE) -> list:
        """
        Transcribe audio with word-level timestamps.
        
        Args:
            audio: Audio signal as numpy array
            sample_rate: Sample rate of the audio
            
        Returns:
            List of dicts with 'text', 'start', 'end' keys
        """
        if not self._model_loaded:
            self._load_model()
            
        if audio.size == 0:
            return []
            
        # Ensure audio is float32
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
            
        try:
            segments, info = self.model.transcribe(
                audio,
                language=self.language,
                beam_size=5,
                word_timestamps=True,
                vad_filter=True
            )
            
            results = []
            for segment in segments:
                results.append({
                    'text': segment.text.strip(),
                    'start': segment.start,
                    'end': segment.end,
                    'words': [
                        {'word': w.word, 'start': w.start, 'end': w.end}
                        for w in (segment.words or [])
                    ]
                })
                
            return results
            
        except Exception as e:
            print(f"Transcription error: {e}")
            return []


class SpeakerTranscriber:
    """Combines speaker verification with transcription."""
    
    def __init__(self, transcriber: Transcriber, 
                 enrolled_speaker_name: str = "Speaker"):
        """
        Initialize speaker-aware transcriber.
        
        Args:
            transcriber: Transcriber instance
            enrolled_speaker_name: Name of the enrolled speaker
        """
        self.transcriber = transcriber
        self.enrolled_speaker_name = enrolled_speaker_name
        self.other_speaker_name = "Other"
        self.transcript_history = []
        
    def transcribe_with_speaker(self, audio: np.ndarray, 
                                 is_same_speaker: bool,
                                 timestamp: float = 0.0) -> dict:
        """
        Transcribe audio and label with speaker.
        
        Args:
            audio: Audio chunk
            is_same_speaker: Whether this is the enrolled speaker
            timestamp: Time offset in seconds
            
        Returns:
            Dict with speaker, text, timestamp, confidence
        """
        text, confidence = self.transcriber.transcribe(audio)
        
        if not text:
            return None
            
        speaker = self.enrolled_speaker_name if is_same_speaker else self.other_speaker_name
        
        result = {
            'speaker': speaker,
            'text': text,
            'timestamp': timestamp,
            'confidence': confidence,
            'is_enrolled': is_same_speaker
        }
        
        self.transcript_history.append(result)
        return result
        
    def get_formatted_transcript(self) -> str:
        """Get the full transcript formatted with speaker labels."""
        lines = []
        for entry in self.transcript_history:
            timestamp = f"[{entry['timestamp']:06.2f}]"
            speaker = entry['speaker']
            text = entry['text']
            lines.append(f"{timestamp} {speaker}: {text}")
        return "\n".join(lines)
        
    def clear_history(self):
        """Clear transcript history."""
        self.transcript_history = []
