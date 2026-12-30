
"""
Reverse Reverb Atmospheric Voice Effect
========================================

Uses:
    FFmpeg for audio decoding
    Pedalboard 0.9.20 for VST3 / Freeverb
    NumPy for audio processing

Processing:
    Original voice
        |
        +-- Dry voice (unaltered)
        |
        +-- Reverse voice
              -> Wet-only reverb
              -> Reverse back
              -> Reduce gain
        |
        +-- Mix with aligned original

Outputs:
    *_swoosh.wav
    *_combined.wav

Original input is NEVER overwritten.
No extra packages required in VoiceStudio.
"""

import argparse
import subprocess
import sys
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
from pedalboard import Reverb, load_plugin


NECTAR_PATH = (
    r"C:\Program Files\Common Files\VST3"
    r"\iZotope\Nectar 4 Reverb.vst3"
)

DEFAULT_OUTPUT = r"D:\voice_effect_test"

SAMPLE_RATE = 48000
BLOCK_SIZE = 2048
MAX_DURATION = 120.0


# ==================================================
# AUDIO LOADING - FFMPEG
# ==================================================

def load_audio(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    print("Decoding audio with FFmpeg...")

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(path),
        "-map", "0:a:0",
        "-t", str(MAX_DURATION),
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "pipe:1",
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg decoding failed:\n"
            + result.stderr.decode(
                errors="replace"
            )
        )

    samples = np.frombuffer(
        result.stdout,
        dtype="<f4",
    ).copy()

    if samples.size == 0:
        raise RuntimeError(
            "FFmpeg returned empty audio."
        )

    duration = samples.size / SAMPLE_RATE

    if not np.all(np.isfinite(samples)):
        raise RuntimeError(
            "Decoded audio contains invalid samples."
        )

    print(
        f"Audio: 1 channel, "
        f"{SAMPLE_RATE} Hz, "
        f"{duration:.2f} seconds"
    )

    if duration >= MAX_DURATION - 0.01:
        raise RuntimeError(
            f"Input reached the {MAX_DURATION}s "
            "test limit. Refusing to process "
            "a possibly truncated recording."
        )

    return samples.reshape(1, -1), SAMPLE_RATE


# ==================================================
# WAV EXPORT
# ==================================================

def save_wav(path, audio, sample_rate):

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    audio = np.asarray(
        audio,
        dtype=np.float32,
    )

    audio = np.clip(
        audio,
        -1.0,
        1.0,
    )

    # Convert float32 to 24-bit-compatible
    # audio using FFmpeg stdin.
    channels = audio.shape[0]

    interleaved = np.ascontiguousarray(
        audio.T,
        dtype="<f4",
    )

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-f", "f32le",
        "-ar", str(sample_rate),
        "-ac", str(channels),
        "-i", "pipe:0",
        "-c:a", "pcm_s24le",
        str(path),
    ]

    subprocess.run(
        command,
        input=interleaved.tobytes(),
        check=True,
    )


# ==================================================
# REVERB PLUGIN
# ==================================================

def create_reverb(engine, character):

    if engine == "nectar":

        if not Path(NECTAR_PATH).exists():
            raise FileNotFoundError(
                NECTAR_PATH
            )

        plugin = load_plugin(
            NECTAR_PATH
        )

        # Wet-only processing.
        plugin.reverb_wet_mix = 100.0
        plugin.reverb_width = 100.0

        plugin.reverb_pre_delay_ms = (
            20.0 if character == "nzoth"
            else 32.0
        )

        plugin.reverb_low_cutoff_hz = 70.0

        plugin.reverb_high_cutoff_hz = (
            4500.0 if character == "nzoth"
            else 3500.0
        )

        plugin.reverb_saturation = 0.0

        plugin.input_gain_db = 0.0
        plugin.output_gain_db = 0.0

        return plugin

    if engine == "freeverb":

        room_size = (
            0.85 if character == "nzoth"
            else 0.90
        )

        return Reverb(
            room_size=room_size,
            damping=0.50,
            wet_level=1.0,
            dry_level=0.0,
            width=1.0,
        )

    raise ValueError(
        f"Unknown engine: {engine}"
    )


# ==================================================
# PROCESS AUDIO IN BLOCKS
# ==================================================

def process_blocks(
    plugin,
    audio,
    sample_rate,
    block_size,
):

    channels, total = audio.shape

    output = np.empty(
        (channels, total),
        dtype=np.float32,
    )

    print(
        f"Processing {total:,} samples "
        f"in {block_size}-sample blocks..."
    )

    for start in range(
        0,
        total,
        block_size,
    ):

        end = min(
            start + block_size,
            total,
        )

        block = np.ascontiguousarray(
            audio[:, start:end],
            dtype=np.float32,
        )

        try:
            processed = plugin.process(
                block,
                sample_rate,
                reset=(start == 0),
            )

        except MemoryError as exc:
            raise RuntimeError(
                "Nectar failed to allocate memory "
                "during small-block processing. "
                "This may indicate a VST3 hosting "
                "compatibility issue."
            ) from exc

        processed = np.asarray(
            processed,
            dtype=np.float32,
        )

        if processed.shape != block.shape:
            raise RuntimeError(
                f"Unexpected plugin output shape: "
                f"{processed.shape}, "
                f"expected {block.shape}"
            )

        if not np.all(np.isfinite(processed)):
            raise RuntimeError(
                "Plugin produced invalid samples."
            )

        output[:, start:end] = processed

    return output


# ==================================================
# REVERSE REVERB
# ==================================================

def create_atmosphere(
    source,
    sr,
    engine,
    character,
    lead,
    block_size,
):

    # Convert mono to stereo.
    stereo = np.repeat(
        source,
        2,
        axis=0,
    ).astype(np.float32)

    # Reverse original voice.
    reversed_voice = np.ascontiguousarray(
        stereo[:, ::-1],
        dtype=np.float32,
    )

    # Append silence for the reverb tail.
    tail_samples = round(
        lead * sr
    )

    padded = np.pad(
        reversed_voice,
        ((0, 0), (0, tail_samples)),
    ).astype(np.float32)

    plugin = create_reverb(
        engine,
        character,
    )

    # Reverb applied while voice is reversed.
    processed = process_blocks(
        plugin,
        padded,
        sr,
        block_size,
    )

    # Reverse again.
    # Reverb tail becomes a swelling lead-in.
    atmosphere = np.ascontiguousarray(
        processed[:, ::-1],
        dtype=np.float32,
    )

    return atmosphere, stereo


# ==================================================
# MIXING
# ==================================================

def mix_audio(
    atmosphere,
    original,
    sr,
    lead,
    wet_db,
):

    lead_samples = round(
        lead * sr
    )

    total = atmosphere.shape[1]

    aligned = np.zeros(
        (2, total),
        dtype=np.float32,
    )

    end = min(
        total,
        lead_samples + original.shape[1],
    )

    available = end - lead_samples

    aligned[
        :,
        lead_samples:end
    ] = original[:, :available]

    # Atmosphere gain.
    wet_gain = 10 ** (
        wet_db / 20.0
    )

    atmosphere = (
        atmosphere * wet_gain
    )

    combined = (
        aligned + atmosphere
    )

    # Shared peak protection.
    peak = float(
        np.max(np.abs(combined))
    )

    if peak > 0.95:
        scale = 0.95 / peak

        combined *= scale
        atmosphere *= scale

    return atmosphere, combined


# ==================================================
# MAIN
# ==================================================

def process(
    source,
    output_dir,
    engine,
    character,
    lead,
    wet_db,
    block_size,
):

    if not 0.5 <= lead <= 15:
        raise ValueError(
            "Lead must be between 0.5 and 15 seconds."
        )

    if block_size < 64:
        raise ValueError(
            "Block size must be >= 64."
        )

    print()
    print(f"Source: {source}")
    print(f"Engine: {engine}")
    print(f"Character: {character}")
    print(f"Lead: {lead} seconds")
    print(f"Wet gain: {wet_db} dB")
    print(f"Block size: {block_size}")

    audio, sr = load_audio(
        source
    )

    atmosphere, stereo = create_atmosphere(
        source=audio,
        sr=sr,
        engine=engine,
        character=character,
        lead=lead,
        block_size=block_size,
    )

    atmosphere, combined = mix_audio(
        atmosphere,
        stereo,
        sr,
        lead,
        wet_db,
    )

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    stem = Path(source).stem

    prefix = (
        f"{stem}_{character}_"
        f"{engine}_{timestamp}"
    )

    swoosh = (
        output_dir /
        f"{prefix}_swoosh.wav"
    )

    finished = (
        output_dir /
        f"{prefix}_combined.wav"
    )

    save_wav(
        swoosh,
        atmosphere,
        sr,
    )

    save_wav(
        finished,
        combined,
        sr,
    )

    print("\nSUCCESS")
    print(f"Swoosh: {swoosh}")
    print(f"Combined: {finished}")
    print(
        f"Output duration: "
        f"{combined.shape[1] / sr:.2f} seconds"
    )


# ==================================================
# CLI
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "input"
    )

    parser.add_argument(
        "--out",
        default=r"D:\voice_effect_test",
    )

    parser.add_argument(
        "--engine",
        choices=["nectar", "freeverb"],
        default="nectar",
    )

    parser.add_argument(
        "--character",
        choices=["cthun", "yogg", "nzoth"],
        default="cthun",
    )

    parser.add_argument(
        "--lead",
        type=float,
        default=4.0,
    )

    parser.add_argument(
        "--wet-db",
        type=float,
        default=-6.0,
    )

    parser.add_argument(
        "--block-size",
        type=int,
        default=BLOCK_SIZE,
    )

    args = parser.parse_args()

    try:
        process(
            source=args.input,
            output_dir=args.out,
            engine=args.engine,
            character=args.character,
            lead=args.lead,
            wet_db=args.wet_db,
            block_size=args.block_size,
        )

    except Exception as exc:
        print(
            f"\nERROR: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
