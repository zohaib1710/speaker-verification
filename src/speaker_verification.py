"""
Main speaker verification system.

Orchestrates audio capture, embedding extraction, and similarity-based
decision making for real-time speaker verification.
"""

import numpy as np
import time
from typing import Tuple, Optional, Dict, Any
import sys
sys.path.insert(0, '.')

from src.audio_capture import AudioCapture, AudioBuffer
from src.embeddings import SpeakerEmbedder
from src.similarity import SimilarityComputer, DecisionMaker, SpeakerDecision
from config import (
    ENROLLMENT_DURATION, ENROLLMENT_CHUNK_SIZE,
    VERIFICATION_CHUNK_SIZE, VERIFICATION_OVERLAP,
    SIMILARITY_THRESHOLD, DECISION_SMOOTHING_WINDOW
)


class SpeakerVerificationSystem:
    """Complete real-time speaker verification system."""
    
    def __init__(self, threshold: float = SIMILARITY_THRESHOLD,
                 smoothing_window: int = DECISION_SMOOTHING_WINDOW,
                 device_id: int = None,
                 native_sample_rate: int = None):
        """
        Initialize the speaker verification system.
        
        Args:
            threshold: Cosine similarity threshold for same-speaker decision
            smoothing_window: Window size for temporal smoothing
            device_id: Audio input device ID (None = default microphone)
            native_sample_rate: Native sample rate of the device (for resampling)
        """
        self.device_id = device_id
        self.audio_capture = AudioCapture(
            chunk_size_seconds=VERIFICATION_CHUNK_SIZE,
            device_id=device_id,
            native_sample_rate=native_sample_rate
        )
        self.embedder = SpeakerEmbedder()
        self.similarity_computer = SimilarityComputer()
        self.decision_maker = DecisionMaker(
            threshold=threshold,
            smoothing_window_size=smoothing_window
        )
        
        # Reference speaker profile
        self.reference_embedding = None
        self.reference_embedding_count = 0
        self.reference_speaker_name = None
        
        # Statistics
        self.verification_stats = {
            'total_chunks_processed': 0,
            'average_similarity': 0.0,
            'false_positives': 0,
            'false_negatives': 0
        }
        
    def enroll_speaker(self, speaker_name: str) -> None:
        """
        Enroll a new speaker by recording their voice.
        
        Args:
            speaker_name: Name of the speaker to enroll
        """
        print(f"\n{'='*60}")
        print(f"ENROLLMENT: {speaker_name}")
        print(f"{'='*60}")
        print(f"Recording {ENROLLMENT_DURATION} seconds of audio...")
        print("Speak naturally and clearly.")
        
        # Record audio
        audio = self.audio_capture.record_duration(ENROLLMENT_DURATION)
        
        # Extract embeddings from chunks
        embeddings, chunk_times = self.embedder.extract_embeddings_from_chunks(
            audio, ENROLLMENT_CHUNK_SIZE
        )
        
        print(f"\nExtracted {len(embeddings)} embeddings")
        
        # Average embeddings for robust reference
        self.reference_embedding = self.embedder.average_embeddings(embeddings)
        self.reference_embedding = self.embedder.normalize_embedding(
            self.reference_embedding
        )
        self.reference_embedding_count = len(embeddings)
        self.reference_speaker_name = speaker_name
        
        # Reset decision history
        self.decision_maker.reset()
        
        print(f"✓ {speaker_name} enrolled successfully!")
        print(f"  Reference profile: averaged from {len(embeddings)} chunks")
        print(f"  Embedding dimension: {len(self.reference_embedding)}")

    def enroll_speaker_from_file(self, audio_file: str, speaker_name: str,
                                 chunk_duration: float = 5.0) -> None:
        """
        Enroll a speaker using an existing audio file.

        Args:
            audio_file: Path to WAV/Audio file
            speaker_name: Name of the speaker
            chunk_duration: Duration of each chunk for embeddings
        """
        import librosa

        print(f"\n{'='*60}")
        print(f"ENROLLMENT FROM FILE: {audio_file}")
        print(f"{'='*60}")

        audio, sr = librosa.load(audio_file, sr=self.audio_capture.sample_rate, mono=True)
        print(f"✓ Audio loaded: {len(audio)} samples, {len(audio)/self.audio_capture.sample_rate:.2f}s")

        embeddings, _ = self.embedder.extract_embeddings_from_chunks(
            audio, chunk_duration=chunk_duration
        )

        self.reference_embedding = self.embedder.average_embeddings(embeddings)
        self.reference_embedding = self.embedder.normalize_embedding(
            self.reference_embedding
        )
        self.reference_embedding_count = len(embeddings)
        self.reference_speaker_name = speaker_name

        self.decision_maker.reset()

        print(f"✓ {speaker_name} enrolled successfully!")
        print(f"  Reference profile: averaged from {len(embeddings)} chunks")
        print(f"  Embedding dimension: {len(self.reference_embedding)}")

    def process_audio_window(self, audio_window: np.ndarray,
                             min_rms: Optional[float] = None) -> Optional[Tuple[SpeakerDecision, float, float]]:
        """
        Process a single audio window and return decision details.

        Args:
            audio_window: Audio samples for the window
            min_rms: Optional RMS threshold to skip silence

        Returns:
            Tuple of (decision, smoothed_score, confidence) or None if skipped
        """
        if self.reference_embedding is None:
            raise RuntimeError("No speaker enrolled. Call enroll_speaker() first.")

        if min_rms is not None:
            rms = float(np.sqrt(np.mean(audio_window ** 2)))
            if rms < min_rms:
                return None

        embedding = self.embedder.extract_embedding(audio_window)
        embedding = self.embedder.normalize_embedding(embedding)

        similarity = self.similarity_computer.cosine_similarity(
            self.reference_embedding, embedding
        )

        decision, smoothed_score, confidence = self.decision_maker.update(similarity)
        return decision, smoothed_score, confidence
        
    def verify_speaker_realtime(self, max_duration: float = 60.0,
                               callback: Optional[callable] = None) -> Dict[str, Any]:
        """
        Verify speaker in real-time continuously.
        
        Args:
            max_duration: Maximum verification duration in seconds
            callback: Optional callback function called with each decision
                     signature: callback(decision, score, confidence)
        
        Returns:
            Dictionary with verification statistics
        """
        if self.reference_embedding is None:
            raise RuntimeError("No speaker enrolled. Call enroll_speaker() first.")
        
        print(f"\n{'='*60}")
        print(f"REAL-TIME VERIFICATION")
        print(f"Reference speaker: {self.reference_speaker_name}")
        print(f"Threshold: {self.decision_maker.threshold:.3f}")
        print(f"Processing chunks of {VERIFICATION_CHUNK_SIZE}s")
        print(f"{'='*60}")
        print("Listening... (Press Ctrl+C to stop)")
        print()
        
        # Initialize audio buffer
        audio_buffer = AudioBuffer(
            sample_rate=self.audio_capture.sample_rate,
            duration_seconds=VERIFICATION_CHUNK_SIZE,
            overlap_ratio=VERIFICATION_OVERLAP
        )
        
        self.audio_capture.start_recording()
        start_time = time.time()
        chunk_count = 0
        
        try:
            while (time.time() - start_time) < max_duration:
                # Get audio chunk from capture
                audio_chunk = self.audio_capture.get_audio_chunk(timeout=2.0)
                if audio_chunk is None:
                    continue
                
                # Add to buffer and get window when ready
                window = audio_buffer.add_samples(audio_chunk)
                if window is None:
                    continue
                
                # Extract embedding from window
                try:
                    embedding = self.embedder.extract_embedding(window)
                    embedding = self.embedder.normalize_embedding(embedding)
                except Exception as e:
                    print(f"Error extracting embedding: {e}")
                    continue
                
                # Compute similarity
                similarity = self.similarity_computer.cosine_similarity(
                    self.reference_embedding, embedding
                )
                
                # Make decision with smoothing
                decision, smoothed_score, confidence = self.decision_maker.update(similarity)
                chunk_count += 1
                
                # Print result
                consistency = self.decision_maker.get_consistency()
                self._print_verification_result(
                    chunk_count, similarity, smoothed_score, 
                    confidence, decision, consistency
                )
                
                # Call callback if provided
                if callback:
                    callback(decision, smoothed_score, confidence)
                    
        except KeyboardInterrupt:
            print("\n\nVerification stopped by user")
        finally:
            self.audio_capture.stop_recording()
        
        # Compute statistics
        avg_similarity = self.decision_maker.get_average_score()
        
        stats = {
            'chunks_processed': chunk_count,
            'average_similarity': avg_similarity,
            'final_decision': self.decision_maker.decision_history[-1] if self.decision_maker.decision_history else None,
            'consistency': consistency,
            'threshold': self.decision_maker.threshold,
            'duration_seconds': time.time() - start_time
        }
        
        self._print_verification_summary(stats)
        
        return stats
        
    def verify_speaker_single_file(self, audio_file: str) -> Dict[str, Any]:
        """
        Verify speaker from an audio file.
        
        Args:
            audio_file: Path to audio file
        
        Returns:
            Verification statistics
        """
        if self.reference_embedding is None:
            raise RuntimeError("No speaker enrolled.")
        
        import librosa
        
        print(f"Loading audio file: {audio_file}")
        audio, sr = librosa.load(audio_file, sr=self.audio_capture.sample_rate, mono=True)
        
        # Extract embedding
        embedding = self.embedder.extract_embedding(audio)
        embedding = self.embedder.normalize_embedding(embedding)
        
        # Compute similarity
        similarity = self.similarity_computer.cosine_similarity(
            self.reference_embedding, embedding
        )
        
        # Make decision
        decision = SpeakerDecision.SAME_SPEAKER if similarity >= self.decision_maker.threshold else SpeakerDecision.DIFFERENT_SPEAKER
        
        print(f"\nSimilarity: {similarity:.4f}")
        print(f"Threshold: {self.decision_maker.threshold:.4f}")
        print(f"Decision: {decision.value}")
        
        return {
            'similarity': similarity,
            'decision': decision.value,
            'audio_duration': len(audio) / self.audio_capture.sample_rate
        }
    
    def _print_verification_result(self, chunk_num: int, score: float,
                                   smoothed_score: float, confidence: float,
                                   decision: SpeakerDecision, consistency: float) -> None:
        """Format and print real-time verification result."""
        threshold = self.decision_maker.threshold
        
        # Color-coded output
        decision_str = f"✓ {decision.value}" if decision == SpeakerDecision.SAME_SPEAKER else f"✗ {decision.value}"
        
        # Threshold bar
        bar_width = 30
        score_pos = int(smoothed_score * bar_width)
        threshold_pos = int(threshold * bar_width)
        
        bar = "─" * bar_width
        bar_list = list(bar)
        if threshold_pos < len(bar_list):
            bar_list[threshold_pos] = "│"
        if score_pos < len(bar_list):
            bar_list[score_pos] = "●"
        bar_visual = "".join(bar_list)
        
        print(
            f"[{chunk_num:3d}] Score: {score:.4f} | Smoothed: {smoothed_score:.4f} | "
            f"Conf: {confidence:.2f} | Consistency: {consistency:.1%} | {decision_str}"
        )
        print(f"      [{bar_visual}]")
        
    def _print_verification_summary(self, stats: Dict[str, Any]) -> None:
        """Print verification session summary."""
        print(f"\n{'='*60}")
        print(f"VERIFICATION SUMMARY")
        print(f"{'='*60}")
        print(f"Chunks processed: {stats['chunks_processed']}")
        print(f"Average similarity: {stats['average_similarity']:.4f}")
        print(f"Threshold: {stats['threshold']:.4f}")
        print(f"Decision consistency: {stats['consistency']:.1%}")
        print(f"Duration: {stats['duration_seconds']:.1f}s")
        print(f"{'='*60}\n")
        
    def set_threshold(self, threshold: float) -> None:
        """Update similarity threshold."""
        if not (0 <= threshold <= 1):
            raise ValueError("Threshold must be in range [0, 1]")
        self.decision_maker.set_threshold(threshold)
        print(f"Threshold updated to {threshold:.4f}")
        
    def reset(self) -> None:
        """Reset reference enrollment and decision history."""
        self.reference_embedding = None
        self.reference_embedding_count = 0
        self.reference_speaker_name = None
        self.decision_maker.reset()
        print("System reset")
