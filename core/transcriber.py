
import os
from faster_whisper import WhisperModel

# GPU configuration
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE_TYPE = os.getenv(
    "WHISPER_COMPUTE_TYPE", "int8_float16"
)

# Translation settings
WHISPER_TASK = os.getenv("WHISPER_TASK", "translate")

_model = None


def load_model():
    """Load Faster-Whisper once and reuse the GPU model."""
    global _model

    if _model is None:
        device = WHISPER_DEVICE
        compute_type = WHISPER_COMPUTE_TYPE

        try:
            _model = WhisperModel(WHISPER_MODEL, device=device, compute_type=compute_type)
        except Exception:
            device = "cpu"
            compute_type = "int8"
            _model = WhisperModel(WHISPER_MODEL, device=device, compute_type=compute_type)

    return _model


def transcribe_chunk(
    chunk_path: str,
    language: str = None,
    task: str = None
) -> str:
    """
    Transcribe or translate an audio chunk.

    language=None: Automatically detect spoken language.
    task=translate: Convert supported speech into English.
    task=transcribe: Write speech in its original language.
    """
 
    model = load_model()

    selected_task = task or WHISPER_TASK

    print(f"Processing: {os.path.basename(chunk_path)}")

    segments, info = model.transcribe(
        chunk_path,
        language=language,
        task=selected_task,
        beam_size=3,
        vad_filter=True,
        condition_on_previous_text=True
    )

    print(
        f"Detected language: {info.language} "
        f"(probability: {info.language_probability:.2f})"
    )

    transcript_parts = []

    # Transcription runs when the generator is iterated.
    for segment in segments:
        text = segment.text.strip()

        if text:
            transcript_parts.append(text)
            print(text)

    return " ".join(transcript_parts).strip()


def transcribe_chunk_whisper(
    chunk_path: str,
    language: str = None
) -> str:
    """Compatibility function for existing project imports."""

    return transcribe_chunk(
        chunk_path,
        language=language,
        task="translate"
    )


def transcribe_all(
    chunks: list,
    language: str = None,
    task: str = None
) -> str:
    """
    Process all audio chunks sequentially using the GPU.
    Automatically detects the spoken language.
    """

    if not chunks:
        raise ValueError("No audio chunks were provided.")

    selected_task = task or WHISPER_TASK

    print("\nStarting GPU transcription...")
    print(f"Model: {WHISPER_MODEL}")
    print(f"Task: {selected_task}")
    print(f"Total chunks: {len(chunks)}")

    full_transcript = []

    for i, chunk in enumerate(chunks):

        print(f"\nTranscribing chunk {i + 1}/{len(chunks)}...")

        text = transcribe_chunk(
            chunk,
            language=language,
            task=selected_task
        )

        if text:
            full_transcript.append(text)

    print("\nTranscription completed successfully.")

    return "\n".join(full_transcript)


if __name__ == "__main__":
    print("Faster-Whisper GPU transcription module ready.")
