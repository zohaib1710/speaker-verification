"""
Utilities for speaker verification system.

Includes audio processing helpers, visualization, and performance profiling.
"""

import numpy as np
import time
from typing import Callable, Optional
import threading


class PerformanceProfiler:
    """Profile system performance metrics."""
    
    def __init__(self):
        """Initialize profiler."""
        self.timings = {}
        self.counters = {}
        
    def start(self, name: str) -> None:
        """Start timing a named operation."""
        if name not in self.timings:
            self.timings[name] = []
        self.timings[name].append({'start': time.time()})
        
    def end(self, name: str) -> None:
        """End timing a named operation."""
        if name in self.timings and self.timings[name]:
            elapsed = time.time() - self.timings[name][-1]['start']
            self.timings[name][-1]['elapsed'] = elapsed
            
    def increment(self, counter: str, amount: int = 1) -> None:
        """Increment a counter."""
        if counter not in self.counters:
            self.counters[counter] = 0
        self.counters[counter] += amount
        
    def get_average(self, name: str) -> float:
        """Get average timing for an operation."""
        if name not in self.timings or not self.timings[name]:
            return 0.0
        times = [t.get('elapsed', 0) for t in self.timings[name]]
        return np.mean(times)
        
    def get_stats(self) -> dict:
        """Get all statistics."""
        stats = {}
        for name, timings_list in self.timings.items():
            times = [t.get('elapsed', 0) for t in timings_list if 'elapsed' in t]
            if times:
                stats[name] = {
                    'avg_ms': np.mean(times) * 1000,
                    'min_ms': np.min(times) * 1000,
                    'max_ms': np.max(times) * 1000,
                    'count': len(times)
                }
        stats.update(self.counters)
        return stats
        
    def print_stats(self) -> None:
        """Print performance statistics."""
        stats = self.get_stats()
        print("\nPerformance Statistics:")
        print("-" * 60)
        for name, value in stats.items():
            if isinstance(value, dict):
                print(f"{name}:")
                print(f"  Average: {value['avg_ms']:.2f}ms")
                print(f"  Min: {value['min_ms']:.2f}ms, Max: {value['max_ms']:.2f}ms")
                print(f"  Count: {value['count']}")
            else:
                print(f"{name}: {value}")
        print("-" * 60)


class CircularAudioBuffer:
    """Circular buffer for fixed-size audio with automatic history."""
    
    def __init__(self, capacity: int):
        """
        Initialize circular buffer.
        
        Args:
            capacity: Maximum buffer size
        """
        self.capacity = capacity
        self.buffer = np.zeros(capacity)
        self.write_pos = 0
        self.is_full = False
        
    def write(self, data: np.ndarray) -> None:
        """Write data to buffer (with wraparound)."""
        n = len(data)
        space_left = self.capacity - self.write_pos
        
        if n <= space_left:
            self.buffer[self.write_pos:self.write_pos + n] = data
            self.write_pos += n
        else:
            # Wrap around
            self.buffer[self.write_pos:] = data[:space_left]
            self.buffer[:n - space_left] = data[space_left:]
            self.write_pos = n - space_left
        
        if self.write_pos >= self.capacity:
            self.is_full = True
            self.write_pos = self.write_pos % self.capacity
            
    def read_all(self) -> np.ndarray:
        """Read current buffer contents (in correct order)."""
        if not self.is_full:
            return self.buffer[:self.write_pos].copy()
        else:
            # Return data in correct chronological order
            return np.concatenate([
                self.buffer[self.write_pos:],
                self.buffer[:self.write_pos]
            ])
            
    def clear(self) -> None:
        """Clear buffer."""
        self.buffer.fill(0)
        self.write_pos = 0
        self.is_full = False


def compute_vad_mask(audio: np.ndarray, sr: int = 16000,
                      frame_length: int = 512,
                      threshold: float = 0.02) -> np.ndarray:
    """
    Simple voice activity detection using energy.
    
    Args:
        audio: Audio signal
        sr: Sample rate
        frame_length: Frame length for energy computation
        threshold: Energy threshold (as fraction of max)
    
    Returns:
        Boolean mask (True = speech, False = silence)
    """
    # Compute frame energies
    n_frames = len(audio) // frame_length
    energies = []
    
    for i in range(n_frames):
        frame = audio[i * frame_length:(i + 1) * frame_length]
        energy = np.sum(frame ** 2)
        energies.append(energy)
    
    energies = np.array(energies)
    max_energy = np.max(energies)
    
    # Threshold
    mask = energies > (threshold * max_energy)
    
    # Expand mask back to sample level
    full_mask = np.repeat(mask, frame_length)
    full_mask = full_mask[:len(audio)]
    
    return full_mask


def apply_vad(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """
    Apply voice activity detection to remove silence.
    
    Args:
        audio: Audio signal
        sr: Sample rate
    
    Returns:
        Audio with silence removed
    """
    mask = compute_vad_mask(audio, sr)
    return audio[mask]


class RollingStatistics:
    """Compute rolling statistics over a window."""
    
    def __init__(self, window_size: int):
        """Initialize."""
        self.window_size = window_size
        self.values = []
        
    def update(self, value: float) -> dict:
        """
        Update with new value.
        
        Returns:
            Dictionary with current statistics
        """
        self.values.append(value)
        if len(self.values) > self.window_size:
            self.values.pop(0)
        
        values_array = np.array(self.values)
        
        return {
            'mean': np.mean(values_array),
            'std': np.std(values_array),
            'min': np.min(values_array),
            'max': np.max(values_array),
            'count': len(self.values)
        }
        
    def reset(self) -> None:
        """Reset statistics."""
        self.values = []


class SafeThreadedQueue:
    """Thread-safe queue with timeout support."""
    
    def __init__(self, maxsize: int = 0):
        """Initialize queue."""
        import queue
        self.queue = queue.Queue(maxsize=maxsize)
        self.lock = threading.Lock()
        
    def put(self, item: any, timeout: Optional[float] = None) -> None:
        """Put item in queue."""
        with self.lock:
            self.queue.put(item, timeout=timeout)
            
    def get(self, timeout: Optional[float] = None) -> any:
        """Get item from queue."""
        with self.lock:
            import queue
            try:
                return self.queue.get(timeout=timeout)
            except queue.Empty:
                return None
                
    def qsize(self) -> int:
        """Get queue size."""
        with self.lock:
            return self.queue.qsize()
