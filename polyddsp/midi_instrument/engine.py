"""MIDI → muted reference audio → streaming features → PolyDDSP output."""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

import numpy as np
import torch

from polyddsp.midi_instrument.events import MidiEvent
from polyddsp.midi_instrument.diagnostics import signal_levels
from polyddsp.midi_instrument.renderer import ReferenceRenderer
from polyddsp.midi_instrument.voices import VoiceAllocator
from polyddsp.model.streaming import StreamingSynthesizer

if TYPE_CHECKING:
    from polyddsp.model.polyddsp import PolyDDSP


class MidiInstrument:
    """Single-stream adapter; renderer and all model state belong to this instance.

    process advances an absolute model-sample clock. Events must lie in its
    half-open interval [sample_position, sample_position + samples). Rendering
    splits at event times and control boundaries. Snapshots are taken at block
    ends, before events at the next block's start, matching feature extraction.
    Reference audio is never included in the returned model output.

    independent_voices batches playback slots as separate monophonic streams:
    each has its own reference features, GRU, oscillator, noise, and reverb state,
    while every stream uses the same trained modules. Outputs are summed.
    """

    def __init__(
        self, model: PolyDDSP, renderer: ReferenceRenderer, *,
        pitch_bend_range: float = 2.0, output_gain: float = 1.0,
        noise_seed: int | None = None,
        independent_voices: bool = False,
    ) -> None:
        if renderer.sample_rate != model.sr:
            raise ValueError("renderer sample rate must match the model")
        if independent_voices and (
            model.n_voices != 1 or not callable(getattr(renderer, "render_voices", None))
        ):
            raise ValueError("independent voices require a monophonic model and isolated reference renderer")
        if output_gain < 0 or not np.isfinite(output_gain):
            raise ValueError("output_gain must be finite and nonnegative")
        self.model = model.eval()
        self.renderer = renderer
        self.n_voices = renderer.n_voices
        self.independent_voices = independent_voices
        self.allocator = VoiceAllocator(renderer, pitch_bend_range=pitch_bend_range)
        self.synth = StreamingSynthesizer.from_model(model, noise_seed=noise_seed).eval()
        self.sample_rate, self.frame_hop = model.sr, model.frame_hop
        self.device = next(model.decoder.parameters()).device
        self.dtype = next(model.decoder.parameters()).dtype
        self.output_gain = output_gain
        self.sample_position = 0
        self._output_position = 0
        self._voice_starts: list[int | None] = [None] * self.n_voices
        self._loudness_state = self._z_state = self._synthesis_state = None
        self._finished = self._closed = False
        self.debug = False
        self.last_diagnostics: dict = {}

    def _output(self, audio: torch.Tensor) -> np.ndarray:
        if self.independent_voices:
            # Unused slots must not add model noise. Gate by output time because
            # interpolation/FIR buffering delays emission relative to input.
            positions = torch.arange(audio.shape[-1], device=audio.device) + self._output_position
            starts = torch.tensor(
                [start if start is not None else self._output_position + audio.shape[-1]
                 for start in self._voice_starts],
                device=audio.device,
            )
            audio = audio.masked_fill(positions.unsqueeze(0) < starts.unsqueeze(1), 0).sum(dim=0)
        else:
            audio = audio[0]
        self._output_position += audio.shape[-1]
        return (audio.detach().cpu().numpy() * self.output_gain).astype(np.float32, copy=False)

    @torch.no_grad()
    def process(self, samples: int, events: Iterable[MidiEvent] = ()) -> np.ndarray:
        if self._finished or self._closed:
            raise RuntimeError("instrument is finished or closed; create a new instance")
        if not isinstance(samples, int) or samples < 0:
            raise ValueError("samples must be a nonnegative integer")
        events = sorted(events, key=lambda event: event.sample)  # stable for simultaneous events
        end = self.sample_position + samples
        if any(not self.sample_position <= event.sample < end for event in events):
            raise ValueError("events must fall within this call's half-open sample interval")
        if samples == 0:
            return np.empty(0, dtype=np.float32)
        audio_parts, pitch_frames, velocity_frames = [], [], []
        event_index = 0
        while self.sample_position < end:
            while event_index < len(events) and events[event_index].sample == self.sample_position:
                self.allocator.handle(events[event_index])
                if self.independent_voices:
                    for slot, voice in enumerate(self.allocator.voices):
                        if voice is not None and self._voice_starts[slot] is None:
                            self._voice_starts[slot] = self.sample_position
                event_index += 1
            next_event = events[event_index].sample if event_index < len(events) else end
            next_frame = (self.sample_position // self.frame_hop + 1) * self.frame_hop
            stop = min(next_event, next_frame, end)
            length = stop - self.sample_position
            if self.independent_voices:
                segment = np.asarray(self.renderer.render_voices(length), dtype=np.float32)
                expected_shape = (self.n_voices, length)
            else:
                segment = np.asarray(self.renderer.render(length), dtype=np.float32)
                expected_shape = (length,)
            if segment.shape != expected_shape or not np.isfinite(segment).all():
                raise RuntimeError("reference renderer must return finite audio of the requested shape")
            audio_parts.append(segment)
            self.sample_position = stop
            if stop % self.frame_hop == 0:
                pitch, velocity = self.allocator.snapshot()
                pitch_frames.append(pitch)
                velocity_frames.append(velocity)
        reference = np.concatenate(audio_parts, axis=-1)
        audio = torch.from_numpy(reference).to(device=self.device, dtype=self.dtype)
        if not self.independent_voices:
            audio = audio.unsqueeze(0)
        loudness, self._loudness_state = self.model.loudness.stream(audio, self._loudness_state)
        z = None
        if self.model.use_z:
            z, self._z_state = self.model.z_encoder.stream(audio, self._z_state)
        if pitch_frames:
            pitch = torch.from_numpy(np.stack(pitch_frames, axis=1)).to(device=self.device, dtype=self.dtype).unsqueeze(0)
            velocity = torch.from_numpy(np.stack(velocity_frames, axis=1)).to(device=self.device, dtype=self.dtype).unsqueeze(0)
            if self.independent_voices:
                pitch = pitch.transpose(0, 1)
                velocity = velocity.transpose(0, 1)
        else:
            shape = (self.n_voices, 1, 0) if self.independent_voices else (1, self.n_voices, 0)
            pitch = audio.new_empty(shape)
            velocity = torch.empty_like(pitch)
        if pitch.shape[-1] != loudness.shape[-1] or (z is not None and z.shape[1] != pitch.shape[-1]):
            raise RuntimeError("reference features and MIDI controls lost frame alignment")
        output, self._synthesis_state = self.synth.process(pitch, velocity, loudness, z, self._synthesis_state)
        rendered = self._output(output)
        if self.debug:
            pitches, velocities = self.allocator.snapshot()
            ld = loudness.detach().cpu().numpy()
            self.last_diagnostics = {
                "reference": signal_levels(reference),
                "model": signal_levels(rendered),
                "active_voices": int(np.count_nonzero(pitches)),
                "pitch_hz": pitches[pitches > 0].tolist(),
                "velocity": velocities[pitches > 0].tolist(),
                "loudness_range": [float(ld.min()), float(ld.max())] if ld.size else None,
                "z": signal_levels(z.detach().cpu().numpy()) if z is not None else None,
                "control_frames": pitch.shape[-1], "model_samples": len(rendered),
            }
        return rendered

    def release_all(self) -> None:
        if self._finished or self._closed:
            raise RuntimeError("instrument is finished or closed")
        self.allocator.all_notes_off()

    def finish(self, *, include_tail: bool = True) -> np.ndarray:
        """Pad at most one final partial hop, flush synthesis, and end the stream.

        Padding advances the actual reference renderer, preserving its decay.
        To hear note releases, call release_all and process a desired release
        interval before finish. include_tail preserves model reverb decay.
        """
        if self._finished or self._closed:
            raise RuntimeError("instrument is finished or closed")
        parts = []
        remainder = self.sample_position % self.frame_hop
        if remainder:
            parts.append(self.process(self.frame_hop - remainder))
        if self._synthesis_state is not None:
            parts.append(self._output(self.synth.flush(self._synthesis_state, include_tail=include_tail)))
        self._finished = True
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)

    def close(self) -> None:
        if not self._closed:
            self.renderer.close()
            self._closed = True

    def __enter__(self) -> MidiInstrument:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
