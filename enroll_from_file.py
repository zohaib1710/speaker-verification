"""
Enroll speaker from existing audio file and verify in real-time.

Usage:
    python enroll_from_file.py
"""

import sys
sys.path.insert(0, '.')

from src.speaker_verification import SpeakerVerificationSystem
from src.audio_capture import select_microphone
import librosa

def main():
    # Select microphone first
    device_id, native_sr = select_microphone()
    
    system = SpeakerVerificationSystem(device_id=device_id, native_sample_rate=native_sr)
    
    audio_file = "record_out (1).wav"
    speaker_name = "Zohaib"
    
    print("=" * 60)
    print(f"ENROLLMENT FROM FILE: {audio_file}")
    print("=" * 60)
    
    try:
        # Load audio file
        print(f"\nLoading audio file: {audio_file}")
        audio, sr = librosa.load(audio_file, sr=16000, mono=True)
        print(f"✓ Audio loaded: {len(audio)} samples, {len(audio)/16000:.2f}s")
        
        # Extract embeddings from chunks
        print(f"\nExtracting embeddings from 5-second chunks...")
        embeddings, times = system.embedder.extract_embeddings_from_chunks(
            audio, chunk_duration=5.0
        )
        print(f"✓ Extracted {len(embeddings)} embeddings")
        
        # Average for reference
        system.reference_embedding = system.embedder.average_embeddings(embeddings)
        system.reference_embedding = system.embedder.normalize_embedding(
            system.reference_embedding
        )
        system.reference_speaker_name = speaker_name
        system.reference_embedding_count = len(embeddings)
        
        print(f"\n✓ {speaker_name} enrolled successfully!")
        print(f"  Reference profile: averaged from {len(embeddings)} chunks")
        print(f"  Embedding dimension: {len(system.reference_embedding)}")
        
        # Start real-time verification
        print(f"\nStarting real-time verification...")
        print("Listening to microphone (Press Ctrl+C to stop)")
        print("=" * 60)
        
        system.verify_speaker_realtime(max_duration=300)
        
    except FileNotFoundError:
        print(f"❌ Error: Audio file '{audio_file}' not found")
        print(f"   Make sure the file exists in: {audio_file}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
