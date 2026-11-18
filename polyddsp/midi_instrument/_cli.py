"""Shared configuration for optional instrument entry points."""
from __future__ import annotations

import argparse
from importlib import import_module


def optional_module(name: str):
    try:
        return import_module(name)
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            f"Optional MIDI dependency {name!r} is unavailable. Run `uv sync --extra midi`; "
            "live audio also requires the native PortAudio library."
        ) from exc


def add_model_arguments(parser: argparse.ArgumentParser, *, required: bool = True) -> None:
    parser.add_argument("--ckpt", required=required)
    parser.add_argument("--soundfont", required=required, help="path to a user-supplied guitar .sf2")
    parser.add_argument("--bank", type=int, default=0)
    parser.add_argument("--preset", type=int, default=24, help="zero-based SF2 preset; GM 24 is nylon guitar")
    parser.add_argument("--reference-gain", type=float, default=0.2)
    parser.add_argument("--output-gain", type=float, default=1.0)
    parser.add_argument("--pitch-bend-range", type=float, default=2.0, help="semitones, shared by patch and controls")
    parser.add_argument("--device", default="cpu", help="model device, e.g. cpu or cuda:0")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--block-frames", type=int, default=4, help="control frames per call; 4 = 16 ms at defaults")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument(
        "--voices", type=int,
        help="playback voice limit (defaults to checkpoint); mono models use independent voice features",
    )


def make_instrument(args):
    import torch

    from polyddsp.infer import load_run
    from polyddsp.midi_instrument.engine import MidiInstrument
    from polyddsp.midi_instrument.renderer import FluidSynthRenderer, IndependentVoiceRenderer

    if args.threads < 1 or args.block_frames < 1:
        raise ValueError("threads and block-frames must be positive")
    voices = getattr(args, "voices", None)
    if voices is not None and not 1 <= voices <= 255:
        raise ValueError("voices must be in [1, 255]")
    torch.set_num_threads(args.threads)
    model, _ = load_run(args.ckpt, args.device, require_streaming=True)
    voices = model.n_voices if voices is None else voices
    independent_voices = model.n_voices == 1 and voices > 1
    if getattr(args, "debug", False):
        from polyddsp.midi_instrument.diagnostics import debug_log
        debug_log(
            "model loaded", checkpoint=args.ckpt, device=args.device, sample_rate=model.sr,
            trained_voices=model.n_voices, voices=voices, independent_voices=independent_voices,
            use_z=model.use_z, use_noise=model.use_noise,
            use_reverb=model.use_reverb, z_scale=model.inference_z_scale,
            noise_scale=model.inference_noise_scale, output_gain=args.output_gain,
        )
        debug_log("loading SoundFont", path=args.soundfont, bank=args.bank,
                  preset=args.preset, reference_gain=args.reference_gain)
    renderer_type = IndependentVoiceRenderer if independent_voices else FluidSynthRenderer
    renderer = renderer_type(
        args.soundfont, model.sr, voices, bank=args.bank, preset=args.preset,
        gain=args.reference_gain, pitch_bend_range=args.pitch_bend_range,
    )
    try:
        return MidiInstrument(
            model, renderer, pitch_bend_range=args.pitch_bend_range,
            output_gain=args.output_gain, noise_seed=args.noise_seed,
            independent_voices=independent_voices,
        )
    except Exception:
        renderer.close()
        raise
