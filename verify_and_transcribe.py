"""
Real-time speaker verification with transcription.
Separates transcripts by speaker (enrolled vs others).

Usage:
    python verify_and_transcribe.py
"""

import os
# Fix OpenMP conflict between PyTorch and faster-whisper
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import time
sys.path.insert(0, '.')

from src.speaker_verification import SpeakerVerificationSystem
from src.audio_capture import select_microphone, AudioCapture, AudioBuffer
from src.transcription import Transcriber, SpeakerTranscriber
from src.similarity import SpeakerDecision
from config import VERIFICATION_CHUNK_SIZE, VERIFICATION_OVERLAP, SAMPLE_RATE
import librosa
import numpy as np


def main():
    # Select microphone
    device_id, native_sr = select_microphone()
    
    # Initialize speaker verification system
    print("\n" + "=" * 60)
    print("INITIALIZING SPEAKER VERIFICATION + TRANSCRIPTION")
    print("=" * 60)
    
    system = SpeakerVerificationSystem(device_id=device_id, native_sample_rate=native_sr)
    
    # Initialize transcriber - using distil model optimized for CPU
    # distil-medium.en: Fast + good quality for English
    # Other options: distil-large-v3 (better accuracy), small, medium, large-v3
    transcriber = Transcriber(
        model_size="distil-medium.en", 
        device="cpu", 
        language="en",
        compute_type="int8"  # Fastest on CPU
    )
    
    # Enroll from file
    audio_file = "record_out (1).wav"
    speaker_name = "Zohaib"
    
    print(f"\nLoading enrollment audio: {audio_file}")
    audio, sr = librosa.load(audio_file, sr=SAMPLE_RATE, mono=True)
    print(f"✓ Audio loaded: {len(audio)} samples, {len(audio)/SAMPLE_RATE:.2f}s")
    
    # Extract embeddings
    print(f"\nExtracting speaker embeddings...")
    embeddings, times = system.embedder.extract_embeddings_from_chunks(
        audio, chunk_duration=5.0
    )
    print(f"✓ Extracted {len(embeddings)} embeddings")
    
    # Set reference embedding
    system.reference_embedding = system.embedder.average_embeddings(embeddings)
    system.reference_embedding = system.embedder.normalize_embedding(
        system.reference_embedding
    )
    system.reference_speaker_name = speaker_name
    
    print(f"\n✓ {speaker_name} enrolled successfully!")
    
    # Initialize speaker transcriber
    speaker_transcriber = SpeakerTranscriber(transcriber, speaker_name)
    
    # Start real-time verification with transcription
    print("\n" + "=" * 60)
    print("REAL-TIME SPEAKER VERIFICATION + TRANSCRIPTION")
    print("=" * 60)
    print(f"Enrolled speaker: {speaker_name}")
    print(f"Threshold: {system.decision_maker.threshold:.3f}")
    print(f"Whisper model: {transcriber.model_size}")
    print("=" * 60)
    print("\nListening... (Press Ctrl+C to stop)\n")
    
    # Use the system's audio capture (already configured with device)
    audio_capture = system.audio_capture
    
    audio_buffer = AudioBuffer(
        sample_rate=SAMPLE_RATE,
        duration_seconds=VERIFICATION_CHUNK_SIZE,
        overlap_ratio=VERIFICATION_OVERLAP
    )
    
    audio_capture.start_recording()
    start_time = time.time()
    chunk_count = 0
    
    # Store transcripts
    all_transcripts = []
    
    try:
        while True:
            # Get audio chunk
            audio_chunk = audio_capture.get_audio_chunk(timeout=2.0)
            if audio_chunk is None:
                continue
            
            # Add to buffer
            window = audio_buffer.add_samples(audio_chunk)
            if window is None:
                continue
            
            chunk_count += 1
            current_time = time.time() - start_time
            
            # Extract embedding and verify speaker
            try:
                embedding = system.embedder.extract_embedding(window)
                embedding = system.embedder.normalize_embedding(embedding)
            except Exception as e:
                continue
            
            # Compute similarity
            similarity = system.similarity_computer.cosine_similarity(
                system.reference_embedding, embedding
            )
            
            # Make decision
            decision, smoothed_score, confidence = system.decision_maker.update(similarity)
            is_same_speaker = (decision == SpeakerDecision.SAME_SPEAKER)
            
            # Transcribe the audio chunk
            transcript_result = speaker_transcriber.transcribe_with_speaker(
                window, 
                is_same_speaker=is_same_speaker,
                timestamp=current_time
            )
            
            # Display result
            speaker_indicator = "✓" if is_same_speaker else "✗"
            speaker_label = speaker_name if is_same_speaker else "Other"
            
            if transcript_result and transcript_result['text']:
                text = transcript_result['text']
                print(f"[{current_time:06.2f}] {speaker_indicator} {speaker_label}: {text}")
                all_transcripts.append(transcript_result)
            else:
                # Show speaker detection even without speech
                status = f"[{current_time:06.2f}] {speaker_indicator} {speaker_label}: (silence/noise) | Score: {smoothed_score:.2f}"
                print(status, end='\r')
                
    except KeyboardInterrupt:
        print("\n\n" + "=" * 60)
        print("STOPPED")
        print("=" * 60)
    finally:
        audio_capture.stop_recording()
    
    # Print final transcript summary
    print("\n" + "=" * 60)
    print("FULL TRANSCRIPT")
    print("=" * 60)
    
    if all_transcripts:
        for entry in all_transcripts:
            timestamp = f"[{entry['timestamp']:06.2f}]"
            speaker = entry['speaker']
            text = entry['text']
            print(f"{timestamp} {speaker}: {text}")
    else:
        print("(No speech detected)")
    
    # Statistics
    print("\n" + "=" * 60)
    print("STATISTICS")
    print("=" * 60)
    
    enrolled_count = sum(1 for t in all_transcripts if t['is_enrolled'])
    other_count = len(all_transcripts) - enrolled_count
    
    print(f"Total utterances: {len(all_transcripts)}")
    print(f"  {speaker_name}: {enrolled_count}")
    print(f"  Other: {other_count}")
    print(f"Duration: {time.time() - start_time:.1f}s")
    print("=" * 60)
    
    # Save transcript to file
    if all_transcripts:
        save_transcript = input("\nSave transcript to file? (y/n): ").strip().lower()
        if save_transcript == 'y':
            filename = f"transcript_{int(time.time())}.txt"
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(f"Speaker Verification Transcript\n")
                f.write(f"Enrolled Speaker: {speaker_name}\n")
                f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 60 + "\n\n")
                for entry in all_transcripts:
                    f.write(f"[{entry['timestamp']:06.2f}] {entry['speaker']}: {entry['text']}\n")
            print(f"✓ Saved to {filename}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Speaker verification + transcription")
    parser.add_argument(
        "--live-api",
        action="store_true",
        help="Use AssemblyAI + GPT live integration instead of local Whisper",
    )

    args, remaining = parser.parse_known_args()

    if args.live_api:
        # Delegate to live meeting system (AssemblyAI + GPT)
        import live_meeting_system
        sys.argv = [sys.argv[0]] + remaining
        live_meeting_system.main()
    else:
        main()
