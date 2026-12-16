"""
Speaker embedding extraction using pretrained models.

Uses SpeechBrain's ECAPA-TDNN model for robust speaker recognition
without requiring model training.
"""

import numpy as np
import torch
import torchaudio
from typing import Tuple, Optional
import sys
sys.path.insert(0, '.')
from config import SAMPLE_RATE, MODEL_NAME, DEVICE


class SpeakerEmbedder:
    """Extract speaker embeddings using SpeechBrain's ECAPA-TDNN model."""
    
    def __init__(self, model_name: str = MODEL_NAME, device: str = DEVICE):
        """
        Initialize the speaker embedding model.
        
        Args:
            model_name: HuggingFace model identifier
            device: "cuda" for GPU or "cpu" for CPU
        """
        self.device = device
        self.model_name = model_name
        self.model = None
        self.sample_rate = SAMPLE_RATE
        
        # Lazy load model on first use
        self._model_loaded = False
        
    def _load_model(self) -> None:
        """Load the SpeechBrain model (lazy loading)."""
        if self._model_loaded:
            return
            
        print(f"Loading SpeechBrain model: {self.model_name}...")
        try:
            from speechbrain.inference.speaker import SpeakerRecognition
            self.model = SpeakerRecognition.from_hparams(
                source=self.model_name,
                savedir="pretrained_models/spkrec-ecapa-voxceleb",
                run_opts={"device": self.device}
            )
            self._model_loaded = True
            print(f"✓ Model loaded on {self.device.upper()}")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
            
    def extract_embedding(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract speaker embedding from audio.
        
        Args:
            audio: Audio signal as numpy array, shape (num_samples,)
                  Should be mono, 16-bit PCM at 16kHz
        
        Returns:
            Speaker embedding as numpy array, shape (192,) for ECAPA-TDNN
        """
        if not self._model_loaded:
            self._load_model()
        
        # Validate input
        if audio.size == 0:
            raise ValueError("Empty audio array")
        if len(audio.shape) != 1:
            raise ValueError(f"Expected 1D audio, got shape {audio.shape}")
            
        # Convert numpy array to torch tensor
        audio_tensor = torch.from_numpy(audio).float().to(self.device)
        
        # Ensure correct sample rate
        if audio_tensor.ndim == 1:
            audio_tensor = audio_tensor.unsqueeze(0)  # Add batch dimension
        
        try:
            # Extract embedding
            with torch.no_grad():
                embedding = self.model.encode_batch(audio_tensor)
            
            # Convert to numpy and flatten
            embedding_np = embedding.squeeze().cpu().numpy()
            return embedding_np
            
        except Exception as e:
            print(f"Error extracting embedding: {e}")
            raise
            
    def extract_embeddings_from_chunks(self, audio: np.ndarray, 
                                       chunk_duration: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract embeddings from multiple chunks of audio.
        Useful for enrollment to get robust reference embedding.
        
        Args:
            audio: Full audio signal as numpy array
            chunk_duration: Duration of each chunk in seconds
        
        Returns:
            Tuple of (embeddings_array, chunk_times)
            - embeddings_array: shape (num_chunks, embedding_dim)
            - chunk_times: start time of each chunk
        """
        chunk_size = int(self.sample_rate * chunk_duration)
        embeddings_list = []
        chunk_times = []
        
        print(f"Extracting embeddings from {len(audio)/self.sample_rate:.1f}s audio...")
        
        for i in range(0, len(audio) - chunk_size + 1, chunk_size):
            chunk = audio[i:i + chunk_size]
            embedding = self.extract_embedding(chunk)
            embeddings_list.append(embedding)
            chunk_times.append(i / self.sample_rate)
            print(f"  Chunk {len(embeddings_list)}: {chunk_times[-1]:.2f}s")
        
        embeddings_array = np.array(embeddings_list)
        return embeddings_array, np.array(chunk_times)
        
    def average_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Average multiple embeddings for robust reference profile.
        
        Args:
            embeddings: Array of shape (num_chunks, embedding_dim)
        
        Returns:
            Averaged embedding of shape (embedding_dim,)
        """
        return np.mean(embeddings, axis=0)
        
    def normalize_embedding(self, embedding: np.ndarray) -> np.ndarray:
        """
        L2-normalize embedding for cosine similarity.
        
        Args:
            embedding: Embedding vector
        
        Returns:
            Normalized embedding
        """
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return embedding
        return embedding / norm


class EmbeddingCache:
    """Cache for embeddings to avoid redundant computations."""
    
    def __init__(self, max_size: int = 100):
        """
        Initialize cache.
        
        Args:
            max_size: Maximum number of cached embeddings
        """
        self.cache = {}
        self.max_size = max_size
        
    def get(self, audio_id: str) -> Optional[np.ndarray]:
        """Get cached embedding."""
        return self.cache.get(audio_id)
        
    def put(self, audio_id: str, embedding: np.ndarray) -> None:
        """Store embedding in cache."""
        if len(self.cache) >= self.max_size:
            # Remove oldest entry (FIFO)
            first_key = next(iter(self.cache))
            del self.cache[first_key]
        self.cache[audio_id] = embedding.copy()
        
    def clear(self) -> None:
        """Clear all cached embeddings."""
        self.cache.clear()
