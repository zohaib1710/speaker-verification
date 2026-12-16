"""
Configuration parameters for the speaker verification system.
"""

# Audio Configuration
SAMPLE_RATE = 16000  # Hz - SpeechBrain models expect 16kHz
AUDIO_CHANNELS = 1   # Mono
DTYPE = "float32"    # Audio dtype

# Enrollment Configuration
ENROLLMENT_DURATION = 30  # seconds - record ~30s of reference speaker
ENROLLMENT_CHUNK_SIZE = 5  # seconds - split enrollment into 5s chunks

# Real-time Verification Configuration
VERIFICATION_CHUNK_SIZE = 5  # seconds - buffer size for real-time processing (longer = better transcription)
VERIFICATION_OVERLAP = 0.5   # overlap ratio (0.5 = 50% overlap) for smoother decisions
LATENCY = VERIFICATION_CHUNK_SIZE  # Expected latency in seconds

# Similarity and Decision Logic
SIMILARITY_THRESHOLD = 0.50  # Cosine similarity threshold for same-speaker decision
DECISION_SMOOTHING_WINDOW = 3  # Rolling average over N chunks (smooths flickering)
CONFIDENCE_MIN_SCORE = 0.50  # Minimum score to consider for decision

# Model Configuration
MODEL_NAME = "speechbrain/spkrec-ecapa-voxceleb"  # Pretrained ECAPA-TDNN model
DEVICE = "cpu"  # Use "cuda" for GPU, "cpu" for CPU

# Logging and Display
SHOW_CONFIDENCE = True
DECISION_UPDATE_INTERVAL = 1  # Update decision every N seconds

# Live API Integration (AssemblyAI + OpenAI)
LIVE_ASR_CHUNK_SECONDS = 0.5  # Audio chunk size for live ASR streaming
SPEAKER_RMS_THRESHOLD = 0.005  # Skip very low-energy windows for embeddings
ENABLE_GPT_ANALYSIS = True  # Enable periodic GPT analysis
GPT_MODEL = "gpt-4o-mini"  # Default GPT model (override with env)
GPT_ANALYSIS_INTERVAL_SECONDS = 120  # Periodic analysis interval
GPT_MAX_CONTEXT_SECONDS = 180  # Rolling transcript window size
GPT_MAX_TOKENS = 400  # Max tokens for analysis response
