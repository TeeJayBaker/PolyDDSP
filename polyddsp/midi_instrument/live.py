"""Live MIDI input with a muted FluidSynth reference and PolyDDSP-only playback."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
import json
import math
from queue import Empty, Full, Queue
from time import perf_counter, sleep

import numpy as np

from polyddsp.midi_instrument._cli import add_model_arguments, make_instrument, optional_module
from polyddsp.midi_instrument.audio import AudioRingBuffer, LinearOutputResampler
from polyddsp.midi_instrument.events import MidiEvent
from polyddsp.midi_instrument.diagnostics import debug_log, signal_levels


class MidiScheduler:
    """Bounded thread-safe input queue with stable ordering and late-event accounting."""

    def __init__(self, capacity: int = 4096) -> None:
        self.queue: Queue[MidiEvent] = Queue(maxsize=capacity)
        self._pending: list[MidiEvent] = []
        self.overflowed = False
        self.late_events = 0

    def put(self, event: MidiEvent) -> None:
        try:
            self.queue.put_nowait(event)
        except Full:
            self.overflowed = True

    def take(self, start: int, end: int) -> list[MidiEvent]:
        if self.overflowed:
            raise RuntimeError("MIDI event queue overflowed; stopping rather than dropping note-off events")
        while True:
            try:
                self._pending.append(self.queue.get_nowait())
            except Empty:
                break
        if len(self._pending) > self.queue.maxsize:
            raise RuntimeError("too many pending future MIDI events")
        self._pending.sort(key=lambda event: event.sample)
        ready = []
        split = 0
        for event in self._pending:
            if event.sample >= end:
                break
            if event.sample < start:
                self.late_events += 1
                event = replace(event, sample=start)
            ready.append(event)
            split += 1
        self._pending = self._pending[split:]
        return ready


def select_midi_port(mido, requested: str | None = None) -> str:
    """Choose the first input, excluding the system's MIDI Through loopback."""
    ports = mido.get_input_names()
    if requested is not None:
        if requested not in ports:
            raise ValueError(f"MIDI input {requested!r} is unavailable. Available inputs: {ports}")
        return requested
    candidates = [port for port in ports if "midi through" not in port.casefold()]
    if not candidates:
        raise RuntimeError(
            "No MIDI input device found. Connect a MIDI controller and retry, "
            "or use --list-midi-ports and --midi-port to select a virtual input."
        )
    return candidates[0]


def run_live(
    instrument, *, midi_port: str | None = None, audio_device=None,
    block_frames: int = 4, output_rate: int | None = None, buffer_blocks: int = 1,
    channel: int | None = None, seconds: float | None = None,
    debug: bool = False,
) -> dict:
    """Run inference on the main worker; the audio callback only copies ready samples.

    Extra buffering and sample-rate conversion are included in this prototype's
    playback path, so core benchmark timing alone is not its end-to-end latency.
    """
    if block_frames < 1 or buffer_blocks < 1 or (
        seconds is not None and (seconds <= 0 or not math.isfinite(seconds))
    ):
        raise ValueError("block_frames, buffer_blocks, and optional seconds must be finite and positive")
    if channel is not None and not 0 <= channel <= 15:
        raise ValueError("channel must be in [0, 15]")
    mido, sd = optional_module("mido"), optional_module("sounddevice")
    instrument.debug = debug
    mido.set_backend("mido.backends.rtmidi")
    midi_port = select_midi_port(mido, midi_port)
    print(f"MIDI input: {midi_port}")
    info = sd.query_devices(audio_device, "output")
    if debug:
        debug_log("devices", midi_inputs=mido.get_input_names(), selected_midi=midi_port,
                  output=info, channel_filter=channel, channel_numbering="zero-based")
    rate = output_rate or round(info["default_samplerate"])
    resampler = LinearOutputResampler(instrument.sample_rate, rate)
    sd.check_output_settings(device=audio_device, channels=1, dtype="float32", samplerate=rate)
    size = block_frames * instrument.frame_hop
    output_size = math.ceil(size * rate / instrument.sample_rate)
    ring = AudioRingBuffer(buffer_blocks * output_size)
    scheduler = MidiScheduler()
    # Explicit startup silence primes playback while the first control blocks are rendered.
    ring.write(np.zeros(output_size, dtype=np.float32))
    origin = perf_counter()
    initial_sample = instrument.sample_position
    callback_errors: Queue[Exception] = Queue(maxsize=1)
    device_statuses = 0
    timings = deque(maxlen=4096)
    deadline_misses = 0
    maximum_ms = 0.0
    budget_ms = size * 1000 / instrument.sample_rate
    debug_messages: Queue = Queue(maxsize=64)
    debug_counts = dict(midi_received=0, midi_accepted=0, midi_filtered=0,
                        midi_unsupported=0, midi_applied=0, midi_log_dropped=0,
                        audio_callbacks=0, device_frames=0, model_samples=0)
    interval_peaks = dict(reference=0.0, model=0.0, playback=0.0)
    last_features: dict = {}
    next_report = origin + 1.0
    last_device_status = None

    def record_message(message, disposition):
        # Only enqueue here. Formatting and terminal I/O happen on the worker.
        if message.type not in {"note_on", "note_off", "control_change", "pitchwheel", "program_change"}:
            return
        try:
            debug_messages.put_nowait((message, disposition))
        except Full:
            debug_counts["midi_log_dropped"] += 1

    def report_debug(*, force=False):
        nonlocal next_report
        if not debug:
            return
        now = perf_counter()
        if not force and now < next_report:
            return
        logged = 0
        while not debug_messages.empty():
            try:
                message, disposition = debug_messages.get_nowait()
            except Empty:
                break
            if logged < 16:
                debug_log("MIDI", disposition=disposition, message=str(message))
                logged += 1
            else:
                debug_counts["midi_log_dropped"] += 1
        debug_log(
            "status", **debug_counts, features=last_features, interval_peak=dict(interval_peaks),
            samples_delivered=ring.samples_read, queued_samples=buffer_blocks * output_size - ring.free,
            underruns=ring.underruns, late_events=scheduler.late_events,
            worker_ms=timings[-1] if timings else None, block_budget_ms=budget_ms,
            deadline_misses=deadline_misses, device_statuses=device_statuses,
            last_device_status=str(last_device_status) if last_device_status else None,
            render_clock_lag_ms=(now - origin) * 1000 - (instrument.sample_position - initial_sample) * 1000 / instrument.sample_rate,
        )
        if not debug_counts["midi_received"]:
            debug_log("hint", message="No MIDI received. Check the selected input and your controller.")
        elif not debug_counts["midi_accepted"]:
            debug_log("hint", message="No playable MIDI accepted. Check the zero-based --channel filter and event types.")
        elif last_features.get("active_voices") and interval_peaks["reference"] == 0:
            debug_log("hint", message="Active notes but reference audio is silent. Check SoundFont bank/preset, key range, and gain.")
        elif interval_peaks["reference"] > 0 and interval_peaks["model"] == 0:
            debug_log("hint", message="Reference has audio but model output is silent. Check checkpoint scales, controls, and output gain.")
        elif interval_peaks["playback"] > 0 and ring.samples_read > output_size:
            debug_log("hint", message="Nonzero audio was generated and the output callback is running. If inaudible, check the selected output and system volume.")
        for name in interval_peaks:
            interval_peaks[name] = 0.0
        next_report = now + 1.0

    def midi_callback(message):
        try:
            if debug:
                debug_counts["midi_received"] += 1
            if channel is not None and getattr(message, "channel", None) != channel:
                if debug:
                    debug_counts["midi_filtered"] += 1
                    record_message(message, "channel filtered")
                return
            # Live input belongs to the next unrendered audio. A wall-clock
            # timestamp drifts ahead of the model during startup or underruns,
            # leaving new notes queued behind an ever-growing rendering delay.
            sample = instrument.sample_position
            event = MidiEvent.from_message(message, sample)
            if event is not None:
                scheduler.put(event)
            if debug:
                debug_counts["midi_accepted" if event is not None else "midi_unsupported"] += 1
                record_message(message, "accepted" if event is not None else "unsupported")
        except Exception as exc:
            try:
                callback_errors.put_nowait(exc)
            except Full:
                pass

    def audio_callback(outdata, frames, time_info, status):
        nonlocal device_statuses, last_device_status
        if status:
            device_statuses += 1
            last_device_status = status
        if debug:
            debug_counts["audio_callbacks"] += 1
            debug_counts["device_frames"] += frames
        ring.read_into(outdata[:, 0])

    print(f"MIDI → PolyDDSP at {instrument.sample_rate} Hz; playback at {rate} Hz. Ctrl-C to stop.")
    try:
        with mido.open_input(midi_port, callback=midi_callback):
            with sd.OutputStream(
                samplerate=rate, blocksize=output_size, device=audio_device,
                channels=1, dtype="float32", latency="low", callback=audio_callback,
            ) as output_stream:
                origin = perf_counter()
                next_report = origin + 1.0
                initial_sample = instrument.sample_position
                if debug:
                    debug_log("audio stream opened", device=getattr(output_stream, "device", audio_device),
                              sample_rate=rate, block_samples=output_size,
                              latency_seconds=getattr(output_stream, "latency", None),
                              model_block_ms=budget_ms, buffer_blocks=buffer_blocks)
                while seconds is None or perf_counter() - origin < seconds:
                    report_debug()
                    if not callback_errors.empty():
                        raise RuntimeError("MIDI input callback failed") from callback_errors.get_nowait()
                    if not output_stream.active:
                        raise RuntimeError("audio output stream stopped unexpectedly")
                    if ring.free < output_size:
                        sleep(0.001)
                        continue
                    start = perf_counter()
                    events = scheduler.take(instrument.sample_position, instrument.sample_position + size)
                    audio = instrument.process(size, events)
                    converted = resampler.process(audio)
                    if debug:
                        debug_counts["midi_applied"] += len(events)
                        debug_counts["model_samples"] += len(audio)
                        last_features = getattr(instrument, "last_diagnostics", {})
                        for name in ("reference", "model"):
                            interval_peaks[name] = max(interval_peaks[name], last_features.get(name, {}).get("peak", 0.0))
                        interval_peaks["playback"] = max(interval_peaks["playback"], signal_levels(converted)["peak"])
                    if not np.isfinite(converted).all():
                        raise RuntimeError("Model produced non-finite audio; run with --debug to inspect reference/features/output")
                    np.clip(converted, -1.0, 1.0, out=converted)
                    elapsed_ms = (perf_counter() - start) * 1000
                    timings.append(elapsed_ms)
                    maximum_ms = max(maximum_ms, elapsed_ms)
                    deadline_misses += elapsed_ms > budget_ms
                    written = 0
                    while written < len(converted):
                        written += ring.write(converted[written:])
                        if written < len(converted):
                            report_debug()
                            if not output_stream.active:
                                raise RuntimeError("audio output stopped while waiting for buffer space")
                            sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        report_debug(force=True)
        instrument.release_all()
    return {
        "model_block_ms": budget_ms, "output_sample_rate": rate,
        "worker_median_ms_recent": float(np.median(timings)) if timings else 0.0,
        "worker_max_ms": maximum_ms, "deadline_misses": deadline_misses,
        "audio_queue_underruns": ring.underruns, "device_statuses": device_statuses,
        "late_midi_events": scheduler.late_events,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", help="streaming checkpoint (.pt), with config.yaml beside it")
    add_model_arguments(parser, required=False)
    parser.add_argument("--midi-port")
    parser.add_argument("--audio-device", help="device index or SoundDevice name query")
    parser.add_argument("--output-rate", type=int, help="defaults to the output device's sample rate")
    parser.add_argument("--buffer-blocks", type=int, default=1)
    parser.add_argument("--channel", type=int, help="optional zero-based source MIDI channel")
    parser.add_argument("--seconds", type=float, help="optional bounded playback duration")
    parser.add_argument("--debug", action="store_true", help="log MIDI events, signal levels, devices and timing once per second")
    parser.add_argument("--list-midi-ports", action="store_true")
    parser.add_argument("--list-audio-devices", action="store_true")
    args = parser.parse_args(argv)
    if args.list_midi_ports:
        mido = optional_module("mido")
        mido.set_backend("mido.backends.rtmidi")
        print("\n".join(mido.get_input_names()))
        return
    if args.list_audio_devices:
        print(optional_module("sounddevice").query_devices())
        return
    if args.model and args.ckpt:
        parser.error("supply the model as a positional argument or --ckpt, not both")
    args.ckpt = args.model or args.ckpt
    if not args.ckpt or not args.soundfont:
        parser.error("MODEL and --soundfont are required for playback")
    device = int(args.audio_device) if args.audio_device and args.audio_device.isdigit() else args.audio_device
    try:
        with make_instrument(args) as instrument:
            stats = run_live(
                instrument, midi_port=args.midi_port, audio_device=device,
                block_frames=args.block_frames, output_rate=args.output_rate,
                buffer_blocks=args.buffer_blocks, channel=args.channel, seconds=args.seconds,
                debug=args.debug,
            )
    except (ValueError, RuntimeError, OSError) as exc:
        if args.debug:
            raise
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
