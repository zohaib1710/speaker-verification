"""
Similarity computation and decision making.

Handles:
- Cosine similarity between embeddings
- Temporal smoothing to avoid flickering
- Decision thresholding with confidence scoring
"""

import numpy as np
from collections import deque
from typing import Tuple, Deque
from enum import Enum


class SpeakerDecision(Enum):
    """Speaker verification decision."""
    SAME_SPEAKER = "SAME_SPEAKER"
    DIFFERENT_SPEAKER = "DIFFERENT_SPEAKER"
    UNKNOWN = "UNKNOWN"


class SimilarityComputer:
    """Compute cosine similarity between speaker embeddings."""
    
    @staticmethod
    def cosine_similarity(embedding1: np.ndarray, 
                         embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
        
        Returns:
            Cosine similarity score in range [0, 1]
        """
        # Normalize embeddings
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        # Compute cosine similarity
        similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)
        # Clamp to [0, 1] in case of numerical errors
        similarity = np.clip(similarity, 0.0, 1.0)
        
        return float(similarity)
        
    @staticmethod
    def euclidean_distance(embedding1: np.ndarray, 
                          embedding2: np.ndarray) -> float:
        """
        Compute Euclidean distance between embeddings.
        (For reference - cosine similarity is preferred for speaker verification)
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
        
        Returns:
            Euclidean distance
        """
        return float(np.linalg.norm(embedding1 - embedding2))


class DecisionMaker:
    """Make speaker verification decisions with temporal smoothing."""
    
    def __init__(self, threshold: float = 0.70, 
                 smoothing_window_size: int = 3,
                 min_confidence: float = 0.50):
        """
        Initialize decision maker.
        
        Args:
            threshold: Cosine similarity threshold for same-speaker decision
            smoothing_window_size: Number of scores to consider for rolling average
            min_confidence: Minimum confidence to make a decision
        """
        self.threshold = threshold
        self.smoothing_window_size = smoothing_window_size
        self.min_confidence = min_confidence
        
        # History for smoothing
        self.score_history: Deque[float] = deque(maxlen=smoothing_window_size)
        self.decision_history: Deque[SpeakerDecision] = deque(
            maxlen=smoothing_window_size
        )
        
    def update(self, score: float) -> Tuple[SpeakerDecision, float, float]:
        """
        Update decision with new similarity score.
        
        Args:
            score: Cosine similarity score
        
        Returns:
            Tuple of (decision, smoothed_score, confidence)
        """
        self.score_history.append(score)
        
        # Compute smoothed score (rolling average)
        smoothed_score = float(np.mean(list(self.score_history)))
        
        # Make decision based on smoothed score
        if smoothed_score >= self.threshold:
            decision = SpeakerDecision.SAME_SPEAKER
        else:
            decision = SpeakerDecision.DIFFERENT_SPEAKER
        
        self.decision_history.append(decision)
        
        # Compute confidence based on distance from threshold
        if decision == SpeakerDecision.SAME_SPEAKER:
            confidence = min(1.0, (smoothed_score - self.threshold) / (1.0 - self.threshold))
        else:
            confidence = min(1.0, (self.threshold - smoothed_score) / self.threshold)
        
        # Increase confidence if decisions are consistent
        if len(self.decision_history) > 1:
            same_count = sum(1 for d in self.decision_history if d == decision)
            consistency = same_count / len(self.decision_history)
            confidence = confidence * consistency
        
        return decision, smoothed_score, max(confidence, self.min_confidence)
        
    def get_average_score(self) -> float:
        """Get average score from history."""
        if not self.score_history:
            return 0.0
        return float(np.mean(list(self.score_history)))
        
    def get_consistency(self) -> float:
        """
        Get decision consistency (0 to 1).
        1.0 means all recent decisions are the same.
        """
        if not self.decision_history or len(self.decision_history) < 2:
            return 0.0
        
        first_decision = self.decision_history[0]
        same_count = sum(1 for d in self.decision_history if d == first_decision)
        return same_count / len(self.decision_history)
        
    def reset(self) -> None:
        """Reset decision history."""
        self.score_history.clear()
        self.decision_history.clear()
        
    def set_threshold(self, threshold: float) -> None:
        """Update similarity threshold."""
        if not (0 <= threshold <= 1):
            raise ValueError("Threshold must be in range [0, 1]")
        self.threshold = threshold


class AdaptiveThresholdDecisionMaker(DecisionMaker):
    """Decision maker that adapts threshold based on recent statistics."""
    
    def __init__(self, initial_threshold: float = 0.70,
                 smoothing_window_size: int = 3,
                 adaptation_rate: float = 0.1):
        """
        Initialize adaptive decision maker.
        
        Args:
            initial_threshold: Initial similarity threshold
            smoothing_window_size: Window size for smoothing
            adaptation_rate: Rate of threshold adaptation (0 to 1)
        """
        super().__init__(initial_threshold, smoothing_window_size)
        self.adaptation_rate = adaptation_rate
        self.stats_window_size = max(10, smoothing_window_size * 3)
        self.extended_history: Deque[float] = deque(maxlen=self.stats_window_size)
        
    def update(self, score: float) -> Tuple[SpeakerDecision, float, float]:
        """Update with adaptive threshold."""
        self.extended_history.append(score)
        
        # Adapt threshold based on recent statistics
        if len(self.extended_history) >= self.stats_window_size // 2:
            scores = np.array(list(self.extended_history))
            mean_score = np.mean(scores)
            std_score = np.std(scores)
            
            # Target: threshold should be at mean + 0.5*std
            target_threshold = mean_score + 0.5 * std_score
            
            # Gradually adapt threshold
            self.threshold = (
                (1 - self.adaptation_rate) * self.threshold +
                self.adaptation_rate * target_threshold
            )
            # Keep in reasonable range
            self.threshold = np.clip(self.threshold, 0.5, 0.85)
        
        return super().update(score)
