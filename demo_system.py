"""
Demo system: Full enrollment and real-time speaker verification.

This script demonstrates:
1. Recording and enrolling a speaker
2. Real-time verification with live microphone input
3. Interactive menu for different operations
"""

import sys
sys.path.insert(0, '.')

from src.speaker_verification import SpeakerVerificationSystem
from config import SIMILARITY_THRESHOLD


def print_menu() -> None:
    """Print main menu."""
    print("\n" + "="*60)
    print("SPEAKER VERIFICATION SYSTEM")
    print("="*60)
    print("1. Enroll a new speaker (30 seconds recording)")
    print("2. Verify speaker in real-time")
    print("3. Adjust similarity threshold")
    print("4. Show system status")
    print("5. Exit")
    print("="*60)


def get_choice() -> str:
    """Get user choice from menu."""
    return input("Select option (1-5): ").strip()


def demo_interactive():
    """Run interactive demo."""
    system = SpeakerVerificationSystem(threshold=SIMILARITY_THRESHOLD)
    
    print("\n" + "="*60)
    print("SPEAKER VERIFICATION SYSTEM - INTERACTIVE DEMO")
    print("="*60)
    print("This system uses SpeechBrain's ECAPA-TDNN model")
    print("for offline speaker recognition.")
    print()
    print("⚠️  Ensure your microphone is connected and working!")
    print("="*60)
    
    while True:
        print_menu()
        choice = get_choice()
        
        if choice == "1":
            speaker_name = input("\nEnter speaker name: ").strip()
            if not speaker_name:
                print("Please enter a valid name")
                continue
            try:
                system.enroll_speaker(speaker_name)
            except Exception as e:
                print(f"❌ Enrollment failed: {e}")
                
        elif choice == "2":
            if system.reference_embedding is None:
                print("❌ No speaker enrolled. Please enroll a speaker first (option 1)")
                continue
            try:
                print(f"\nVerifying {system.reference_speaker_name}...")
                system.verify_speaker_realtime(max_duration=120)
            except Exception as e:
                print(f"❌ Verification failed: {e}")
                
        elif choice == "3":
            try:
                current_threshold = system.decision_maker.threshold
                print(f"\nCurrent threshold: {current_threshold:.4f}")
                new_threshold = float(input("Enter new threshold (0.0-1.0): "))
                system.set_threshold(new_threshold)
            except ValueError:
                print("Invalid threshold value")
            except Exception as e:
                print(f"❌ Error: {e}")
                
        elif choice == "4":
            print("\n" + "="*60)
            print("SYSTEM STATUS")
            print("="*60)
            if system.reference_embedding is None:
                print("Reference speaker: None (not enrolled)")
            else:
                print(f"Reference speaker: {system.reference_speaker_name}")
                print(f"Reference embedding dimension: {len(system.reference_embedding)}")
                print(f"Embeddings averaged: {system.reference_embedding_count}")
            print(f"Similarity threshold: {system.decision_maker.threshold:.4f}")
            print(f"Smoothing window: {system.decision_maker.smoothing_window_size}")
            print("="*60)
            
        elif choice == "5":
            print("\nExiting... Goodbye!")
            break
        else:
            print("Invalid choice. Please select 1-5.")


def demo_predefined():
    """Run demo with predefined speaker (no microphone required for testing)."""
    print("\n" + "="*60)
    print("DEMO MODE - Using synthesized audio")
    print("="*60)
    print("In a real scenario, you would record actual speaker audio.")
    print()
    
    system = SpeakerVerificationSystem(threshold=0.70)
    
    # For demonstration, we'll show system status
    print("System initialized with:")
    print("  - ECAPA-TDNN speaker embedding model")
    print("  - Cosine similarity comparison")
    print("  - Temporal smoothing (rolling average)")
    print()
    print("To use with real audio:")
    print("  1. Call system.enroll_speaker('Name')")
    print("  2. Call system.verify_speaker_realtime()")
    print()
    print("Example integration code available in README.md")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Real-time speaker verification system"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run in demo mode (no microphone required)"
    )
    
    args = parser.parse_args()
    
    if args.demo:
        demo_predefined()
    else:
        demo_interactive()
