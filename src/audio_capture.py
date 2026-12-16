"""
Real-time audio capture from microphone with buffering.

Handles:
- Microphone input streaming
- Short-term buffering for processing windows
- Audio normalization and quality checks
"""

import numpy as np
import sounddevice as sd
import threading
import queue
import time
from typing import Callable, Optional
from collections import deque
import sys
sys.path.insert(0, '.')
from config import SAMPLE_RATE, AUDIO_CHANNELS, DTYPE


def list_microphones() -> list:
    """
    List all available input (microphone) devices.
    
    Returns:
        List of tuples: (device_id, device_name, max_input_channels, default_samplerate)
    """
    devices = sd.query_devices()
    microphones = []
    for i, dev in enumerate(devices):
        if dev['max_input_channels'] > 0:
            microphones.append((i, dev['name'], dev['max_input_channels'], dev['default_samplerate']))
    return microphones


def select_microphone() -> tuple:
    """
    Interactive microphone selection.
    
    Returns:
        Tuple of (device_id, native_sample_rate)
    """
    mics = list_microphones()
    
    if not mics:
        print("No microphones found!")
        return None, None
    
    print("\n" + "=" * 60)
    print("AVAILABLE MICROPHONES")
    print("=" * 60)
    
    # Get default device
    default_device = sd.default.device
    if isinstance(default_device, tuple):
        default_input = default_device[0]
    else:
        default_input = default_device
    
    default_sr = 44100
    for idx, (dev_id, name, channels, sr) in enumerate(mics):
        default_marker = " [DEFAULT]" if dev_id == default_input else ""
        print(f"  {idx + 1}. [{dev_id}] {name} ({channels}ch, {int(sr)}Hz){default_marker}")
        if dev_id == default_input:
            default_sr = sr
    
    print("=" * 60)
    
    while True:
        try:
            choice = input(f"Select microphone (1-{len(mics)}) or press Enter for default: ").strip()
            if choice == "":
                # Use default
                print(f"Using default microphone")
                return default_input, default_sr
            
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(mics):
                selected = mics[choice_idx]
                print(f"Selected: {selected[1]}")
                return selected[0], selected[3]  # device_id, sample_rate
            else:
                print(f"Please enter a number between 1 and {len(mics)}")
        except ValueError:
            print("Invalid input. Please enter a number.")


class AudioCapture:
    """Captures audio from microphone in real-time with buffering."""
    
    def __init__(self, sample_rate: int = SAMPLE_RATE, 
                 channels: int = AUDIO_CHANNELS,
                 chunk_size_seconds: float = 2.0,
                 device_id: int = None,
                 native_sample_rate: int = None):
        """
        Initialize audio capture.
        
        Args:
            sample_rate: Target sampling rate in Hz (default: 16000)
            channels: Number of audio channels (default: 1 for mono)
            chunk_size_seconds: Duration of each audio chunk in seconds
            device_id: Specific audio input device ID (None = default)
            native_sample_rate: Native sample rate of device (for resampling)
        """
        self.target_sample_rate = sample_rate
        self.channels = channels
        self.chunk_size_seconds = chunk_size_seconds
        self.device_id = device_id
        
        # Determine actual capture sample rate
        if native_sample_rate and native_sample_rate != sample_rate:
            self.capture_sample_rate = int(native_sample_rate)
            self.needs_resampling = True
            print(f"Will capture at {self.capture_sample_rate}Hz and resample to {sample_rate}Hz")
        else:
            self.capture_sample_rate = sample_rate
            self.needs_resampling = False
        
        self.sample_rate = sample_rate  # For compatibility
        self.chunk_size_samples = int(self.capture_sample_rate * chunk_size_seconds)
        self.target_chunk_samples = int(sample_rate * chunk_size_seconds)
        
        self.is_recording = False
        self.stream = None
        self.audio_queue = queue.Queue()
        self.recording_thread = None
        
    def start_recording(self) -> None:
        """Start capturing audio from microphone."""
        if self.is_recording:
            print("Already recording!")
            return
            
        self.is_recording = True
        self.recording_thread = threading.Thread(target=self._record_thread, daemon=True)
        self.recording_thread.start()
        print(f"Recording started ({self.capture_sample_rate}Hz, {self.channels} channel)")
        
    def stop_recording(self) -> None:
        """Stop capturing audio."""
        self.is_recording = False
        if self.recording_thread:
            self.recording_thread.join(timeout=2.0)
        print("Recording stopped")
    
    def _resample(self, audio: np.ndarray) -> np.ndarray:
        """Resample audio to target sample rate using scipy."""
        from scipy import signal
        num_samples = int(len(audio) * self.target_sample_rate / self.capture_sample_rate)
        resampled = signal.resample(audio, num_samples)
        return resampled.astype(np.float32)
        
    def _record_thread(self) -> None:
        """Background thread for continuous audio capture."""
        try:
            with sd.InputStream(
                device=self.device_id,
                samplerate=self.capture_sample_rate,
                channels=self.channels,
                dtype=DTYPE,
                blocksize=self.chunk_size_samples,
                latency='low'
            ) as stream:
                while self.is_recording:
                    audio_chunk, overflowed = stream.read(self.chunk_size_samples)
                    if overflowed:
                        print("⚠️  Audio buffer overflow - some samples were lost")
                    
                    # Convert to mono if needed and flatten
                    if audio_chunk.ndim > 1:
                        audio_chunk = np.mean(audio_chunk, axis=1)
                    else:
                        audio_chunk = audio_chunk.flatten()
                    
                    # Resample if needed
                    if self.needs_resampling:
                        audio_chunk = self._resample(audio_chunk)
                    
                    # Queue the audio chunk
                    self.audio_queue.put(audio_chunk.copy())
                    
        except Exception as e:
            print(f"Error in audio stream: {e}")
            self.is_recording = False
            
    def get_audio_chunk(self, timeout: float = 2.0) -> Optional[np.ndarray]:
        """
        Get the next audio chunk from the buffer.
        
        Args:
            timeout: Wait timeout in seconds
            
        Returns:
            Audio chunk as numpy array, or None if timeout
        """
        try:
            return self.audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None
            
    def record_duration(self, duration_seconds: float) -> np.ndarray:
        """
        Record audio for a specific duration and return as single array.
        
        Args:
            duration_seconds: Duration to record in seconds
            
        Returns:
            Audio array of shape (num_samples,)
        """
        print(f"Recording for {duration_seconds} seconds...")
        
        self.start_recording()
        audio_list = []
        chunks_needed = int(np.ceil(duration_seconds / self.chunk_size_seconds))
        
        for i in range(chunks_needed):
            chunk = self.get_audio_chunk(timeout=5.0)
            if chunk is None:
                print(f"Timeout waiting for audio chunk {i}")
                break
            audio_list.append(chunk)
            elapsed = (i + 1) * self.chunk_size_seconds
            print(f"  Recorded: {elapsed:.1f}s / {duration_seconds:.1f}s")
        
        self.stop_recording()
        
        # Concatenate all chunks and trim to exact duration
        if not audio_list:
            raise RuntimeError("No audio recorded")
            
        audio = np.concatenate(audio_list)
        samples_needed = int(self.sample_rate * duration_seconds)
        audio = audio[:samples_needed]
        
        print(f"✓ Recording complete: {len(audio)} samples, {len(audio)/self.sample_rate:.2f}s")
        return audio
        
    def get_device_list(self) -> None:
        """Print available audio devices."""
        print("\nAvailable audio devices:")
        print(sd.query_devices())
        
    def set_device(self, device_id: int) -> None:
        """Set the audio input device."""
        sd.default.device = device_id


class AudioBuffer:
    """Circular buffer for audio with windowing and overlap."""
    
    def __init__(self, sample_rate: int, duration_seconds: float, 
                 overlap_ratio: float = 0.5):
        """
        Initialize audio buffer with overlap support.
        
        Args:
            sample_rate: Sampling rate in Hz
            duration_seconds: Duration of buffer window in seconds
            overlap_ratio: Overlap between consecutive windows (0.5 = 50%)
        """
        self.sample_rate = sample_rate
        self.duration = duration_seconds
        self.buffer_size = int(sample_rate * duration_seconds)
        self.overlap_ratio = overlap_ratio
        self.hop_size = int(self.buffer_size * (1 - overlap_ratio))
        
        self.buffer = deque(maxlen=self.buffer_size)
        self.window_count = 0
        
    def add_samples(self, samples: np.ndarray) -> Optional[np.ndarray]:
        """
        Add samples to buffer and return window when ready.
        
        Returns:
            Audio window as numpy array, or None if window not complete yet
        """
        for sample in samples:
            self.buffer.append(sample)
        
        # Return window when we have enough samples
        if len(self.buffer) >= self.buffer_size:
            self.window_count += 1
            return np.array(self.buffer)
        return None
        
    def get_remaining(self) -> Optional[np.ndarray]:
        """Get remaining samples in buffer."""
        if len(self.buffer) > 0:
            return np.array(self.buffer)
        return None
