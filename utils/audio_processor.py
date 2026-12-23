
import os
import yt_dlp
from pydub import AudioSegment

DOWNLOAD_DIR = "downloads"

os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def download_youtube_audio(url: str) -> str:
    """Download YouTube audio and convert it to WAV."""

    print("Downloading YouTube audio...")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s"),
        "noplaylist": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
        "quiet": True,
        "no_warnings": False,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

        filename = ydl.prepare_filename(info)
        wav_path = os.path.splitext(filename)[0] + ".wav"

    if not os.path.exists(wav_path):
        raise FileNotFoundError(
            f"YouTube audio conversion failed: {wav_path}"
        )

    print(f"Downloaded audio: {wav_path}")

    return wav_path


def convert_to_wav(input_path: str) -> str:
    """
    Convert audio or video into standard WAV:
    Mono channel, 16 kHz sample rate.
    """

    if not os.path.isfile(input_path):
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    print(f"Converting file: {input_path}")

    output_path = os.path.splitext(input_path)[0] + "_converted.wav"

    audio = AudioSegment.from_file(input_path)

    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(16000)
    audio = audio.set_sample_width(2)

    audio.export(output_path, format="wav")

    print(f"Converted successfully: {output_path}")

    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 5) -> list:
    """
    Split long audio into smaller WAV chunks.
    Five-minute chunks help manage processing and memory.
    """

    print("Splitting audio into chunks...")

    audio = AudioSegment.from_wav(wav_path)

    chunk_ms = chunk_minutes * 60 * 1000

    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):

        chunk = audio[start:start + chunk_ms]

        chunk_filename = (
            f"{os.path.splitext(wav_path)[0]}_chunk_{i}.wav"
        )

        chunk.export(chunk_filename, format="wav")

        chunks.append(chunk_filename)

    print(f"Created {len(chunks)} audio chunks.")

    return chunks


def process_input(source: str) -> list:
    """
    Accept either:
    - YouTube URL
    - Local audio file
    - Local video file
    """

    source = source.strip()

    if source.startswith(("http://", "https://")):

        print("YouTube URL detected.")

        wav_path = download_youtube_audio(source)

    else:

        print("Local audio/video file detected.")

        wav_path = source

    # Standardize audio before transcription.
    converted_path = convert_to_wav(wav_path)

    # Split long recordings.
    chunks = chunk_audio(converted_path)

    print(
        f"Audio processing completed. "
        f"Total chunks: {len(chunks)}"
    )

    return chunks
