"""
Live meeting system:
- Streams audio to AssemblyAI for live transcription
- Runs local ECAPA speaker verification in parallel
- Labels transcripts with speaker name
- Periodically sends labeled transcript slices to GPT for analysis

Usage:
    python live_meeting_system.py --enroll-file "record_out (1).wav" --speaker-name "Zohaib"

Env:
    ASSEMBLYAI_API_KEY
    OPENAI_API_KEY
    OPENAI_GPT_MODEL (optional)
"""

import os
import sys
import time
import threading
import queue
from dataclasses import dataclass
from typing import Optional, List
import numpy as np

sys.path.insert(0, ".")

# Load environment variables from .env if available
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from src.audio_capture import AudioCapture, AudioBuffer, select_microphone
from src.speaker_verification import SpeakerVerificationSystem
from src.similarity import SpeakerDecision
from config import (
    SAMPLE_RATE, VERIFICATION_CHUNK_SIZE, VERIFICATION_OVERLAP,
    LIVE_ASR_CHUNK_SECONDS, SPEAKER_RMS_THRESHOLD,
    ENABLE_GPT_ANALYSIS, GPT_MODEL, GPT_ANALYSIS_INTERVAL_SECONDS,
    GPT_MAX_CONTEXT_SECONDS, GPT_MAX_TOKENS
)


@dataclass
class DecisionEntry:
    start: float
    end: float
    label: str
    score: float
    confidence: float


class DecisionTimeline:
    def __init__(self, max_seconds: float = 300.0):
        self.max_seconds = max_seconds
        self._items: List[DecisionEntry] = []
        self._lock = threading.Lock()

    def add(self, start: float, end: float, label: str, score: float, confidence: float) -> None:
        with self._lock:
            self._items.append(DecisionEntry(start, end, label, score, confidence))
            self._prune(end)

    def _prune(self, current_time: float) -> None:
        cutoff = current_time - self.max_seconds
        self._items = [i for i in self._items if i.end >= cutoff]

    def label_for(self, t: float, default_label: str = "Other") -> str:
        with self._lock:
            if not self._items:
                return default_label
            for item in reversed(self._items):
                if item.start <= t <= item.end:
                    return item.label
            # Fallback: nearest by end time
            nearest = min(self._items, key=lambda i: abs(i.end - t))
            return nearest.label if nearest else default_label


class TranscriptBuffer:
    def __init__(self):
        self._items = []
        self._lock = threading.Lock()

    def add(self, timestamp: float, speaker: str, text: str) -> None:
        if not text:
            return
        with self._lock:
            self._items.append((timestamp, speaker, text))

    def get_recent_text(self, max_seconds: float) -> str:
        cutoff = time.monotonic() - max_seconds
        with self._lock:
            recent = [i for i in self._items if i[0] >= cutoff]
        lines = [f"{speaker}: {text}" for _, speaker, text in recent]
        return "\n".join(lines).strip()


class AssemblyAILiveClient:
    def __init__(self, sample_rate: int, on_final):
        try:
            import assemblyai as aai
            from assemblyai.streaming.v3 import (
                StreamingClient,
                StreamingClientOptions,
                StreamingEvents,
                StreamingParameters,
            )
        except Exception as exc:
            raise RuntimeError("assemblyai package not installed. Run pip install -r requirements.txt") from exc

        api_key = os.getenv("ASSEMBLYAI_API_KEY")
        if not api_key:
            raise RuntimeError("ASSEMBLYAI_API_KEY is not set")

        aai.settings.api_key = api_key

        self.sample_rate = sample_rate
        self._on_final = on_final

        self._StreamingEvents = StreamingEvents
        self._StreamingParameters = StreamingParameters

        self._client = StreamingClient(
            StreamingClientOptions(
                api_key=api_key,
                api_host="streaming.assemblyai.com",
            )
        )

        self._client.on(StreamingEvents.Begin, self._on_open)
        self._client.on(StreamingEvents.Turn, self._on_turn)
        self._client.on(StreamingEvents.Termination, self._on_close)
        self._client.on(StreamingEvents.Error, self._on_error)

    def _on_open(self, _client=None, _event=None):
        print("AssemblyAI connection opened")

    def _on_close(self, _client=None, _event=None):
        print("AssemblyAI connection closed")

    def _on_error(self, _client=None, error=None):
        print(f"AssemblyAI error: {error}")

    def _on_turn(self, _client=None, event=None):
        if event is None:
            event = _client
        text = getattr(event, "transcript", "")
        if not text:
            return

        end_of_turn = bool(getattr(event, "end_of_turn", False))
        is_formatted = bool(getattr(event, "turn_is_formatted", False))

        # Only emit finalized turns. If formatted turns are enabled, prefer formatted.
        if not end_of_turn:
            return
        if hasattr(event, "turn_is_formatted") and not is_formatted:
            return

        start_s = getattr(event, "audio_start", None)
        end_s = getattr(event, "audio_end", None)

        if start_s is not None:
            start_s = float(start_s) / 1000.0
        if end_s is not None:
            end_s = float(end_s) / 1000.0

        if start_s is None or end_s is None:
            now = time.monotonic()
            start_s = now
            end_s = now

        self._on_final(text, start_s, end_s, event)

    def connect(self):
        self._client.connect(
            self._StreamingParameters(
                sample_rate=self.sample_rate,
                encoding="pcm_s16le",
                format_turns=True,
                speech_model="universal-streaming-english",
            )
        )

    def stream(self, audio_bytes: bytes):
        self._client.stream(audio_bytes)

    def close(self):
        self._client.disconnect(terminate=True)


class GPTAnalyzer:
    def __init__(self, model: str):
        try:
            from openai import OpenAI
        except Exception as exc:
            raise RuntimeError("openai package not installed. Run pip install -r requirements.txt") from exc

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def analyze(self, transcript: str) -> str:
        if not transcript.strip():
            return ""

        prompt = (
            "You are a meeting analyst. Provide a concise summary, key decisions, "
            "action items, and open questions based only on the transcript. "
            "If something is unclear, say so. Keep it brief."
        )

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": transcript},
            ],
            temperature=0.2,
            max_tokens=GPT_MAX_TOKENS,
        )

        return resp.choices[0].message.content.strip()


def _float_to_pcm16(audio: np.ndarray) -> bytes:
    audio = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio * 32767.0).astype(np.int16)
    return audio_int16.tobytes()


def _speaker_worker(system: SpeakerVerificationSystem,
                    window_queue: "queue.Queue",
                    timeline: DecisionTimeline,
                    stop_event: threading.Event):
    while not stop_event.is_set():
        try:
            item = window_queue.get(timeout=0.2)
        except queue.Empty:
            continue
        if item is None:
            break
        window, start_t, end_t = item

        result = system.process_audio_window(window, min_rms=SPEAKER_RMS_THRESHOLD)
        if result is None:
            continue
        decision, score, confidence = result
        label = system.reference_speaker_name if decision == SpeakerDecision.SAME_SPEAKER else "Other"
        timeline.add(start_t, end_t, label, score, confidence)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Live meeting system with AssemblyAI + ECAPA + GPT")
    parser.add_argument("--enroll-file", type=str, default=None, help="Path to enrollment WAV")
    parser.add_argument("--speaker-name", type=str, default="Reference", help="Enrolled speaker name")
    parser.add_argument("--max-duration", type=int, default=0, help="Max duration in seconds (0 = unlimited)")
    parser.add_argument("--no-gpt", action="store_true", help="Disable GPT analysis")
    args = parser.parse_args()

    device_id, native_sr = select_microphone()

    system = SpeakerVerificationSystem(device_id=device_id, native_sample_rate=native_sr)
    if args.enroll_file:
        system.enroll_speaker_from_file(args.enroll_file, args.speaker_name)
    else:
        system.enroll_speaker(args.speaker_name)

    timeline = DecisionTimeline(max_seconds=300.0)
    transcript_buffer = TranscriptBuffer()

    gpt_enabled = ENABLE_GPT_ANALYSIS and not args.no_gpt
    gpt_model = os.getenv("OPENAI_GPT_MODEL", GPT_MODEL)
    gpt_analyzer = GPTAnalyzer(gpt_model) if gpt_enabled else None

    session_start = time.monotonic()

    def on_final_transcript(text, start_s, end_s, raw):
        # AssemblyAI timestamps are relative to stream start
        if start_s is not None:
            segment_time = float(start_s)
        else:
            segment_time = time.monotonic() - session_start
        speaker = timeline.label_for(segment_time)
        line = f"{speaker}: {text}"
        print(line)
        transcript_buffer.add(time.monotonic(), speaker, text)

    live_client = AssemblyAILiveClient(sample_rate=SAMPLE_RATE, on_final=on_final_transcript)
    live_client.connect()

    audio_capture = AudioCapture(
        sample_rate=SAMPLE_RATE,
        chunk_size_seconds=LIVE_ASR_CHUNK_SECONDS,
        device_id=device_id,
        native_sample_rate=native_sr,
    )

    audio_buffer = AudioBuffer(
        sample_rate=SAMPLE_RATE,
        duration_seconds=VERIFICATION_CHUNK_SIZE,
        overlap_ratio=VERIFICATION_OVERLAP,
    )

    window_queue = queue.Queue(maxsize=10)
    stop_event = threading.Event()

    worker = threading.Thread(
        target=_speaker_worker,
        args=(system, window_queue, timeline, stop_event),
        daemon=True,
    )
    worker.start()

    def analysis_loop():
        if not gpt_analyzer:
            return
        while not stop_event.is_set():
            time.sleep(GPT_ANALYSIS_INTERVAL_SECONDS)
            text = transcript_buffer.get_recent_text(GPT_MAX_CONTEXT_SECONDS)
            if not text:
                continue
            try:
                analysis = gpt_analyzer.analyze(text)
                if analysis:
                    print("\n[GPT Analysis]\n" + analysis + "\n")
            except Exception as exc:
                print(f"GPT analysis error: {exc}")

    analysis_thread = threading.Thread(target=analysis_loop, daemon=True)
    analysis_thread.start()

    print("\nListening... (Press Ctrl+C to stop)")
    audio_capture.start_recording()
    start_time = time.monotonic()

    try:
        while True:
            if args.max_duration and (time.monotonic() - start_time) >= args.max_duration:
                break

            chunk = audio_capture.get_audio_chunk(timeout=2.0)
            if chunk is None:
                continue

            live_client.stream(_float_to_pcm16(chunk))

            window = audio_buffer.add_samples(chunk)
            if window is None:
                continue

            end_t = time.monotonic() - session_start
            start_t = end_t - VERIFICATION_CHUNK_SIZE
            try:
                window_queue.put_nowait((window, start_t, end_t))
            except queue.Full:
                pass

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        stop_event.set()
        audio_capture.stop_recording()
        live_client.close()
        window_queue.put(None)
        worker.join(timeout=1.0)


if __name__ == "__main__":
    main()
