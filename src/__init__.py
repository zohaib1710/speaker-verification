"""
Real-time Speaker Verification System

A production-ready Python system for offline speaker recognition using
SpeechBrain's ECAPA-TDNN pretrained model.

Key Components:
- audio_capture: Microphone streaming and buffering
- embeddings: Speaker embedding extraction
- similarity: Cosine similarity and decision making
- speaker_verification: Main orchestration system
- utils: Performance profiling and utilities

Usage:
    from src.speaker_verification import SpeakerVerificationSystem
    
    system = SpeakerVerificationSystem()
    system.enroll_speaker("Alice")
    system.verify_speaker_realtime()
"""

__version__ = "1.0.0"
__author__ = "Speaker Recognition System"

from .audio_capture import AudioCapture, AudioBuffer
from .embeddings import SpeakerEmbedder, EmbeddingCache
from .similarity import SimilarityComputer, DecisionMaker, SpeakerDecision
from .speaker_verification import SpeakerVerificationSystem

__all__ = [
    "AudioCapture",
    "AudioBuffer",
    "SpeakerEmbedder",
    "EmbeddingCache",
    "SimilarityComputer",
    "DecisionMaker",
    "SpeakerDecision",
    "SpeakerVerificationSystem",
]
