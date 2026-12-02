"""Playback utilities can be validated without opening an audio or MIDI device."""
from __future__ import annotations

from itertools import cycle
from types import SimpleNamespace

import numpy as np
import pytest

from polyddsp.midi_instrument.audio import AudioRingBuffer, LinearOutputResampler
from polyddsp.midi_instrument.events import MidiEvent
from polyddsp.midi_instrument.live import MidiScheduler, run_live


@pytest.mark.parametrize("output_rate", [16000, 44100, 48000])
@pytest.mark.parametrize("sizes", [(1,), (17, 0, 7), (999,)])
def test_output_resampling_is_chunk_independent_and_does_not_drift(output_rate, sizes):
    audio = np.random.default_rng(97).normal(size=129).astype(np.float32)
    resampler = LinearOutputResampler(16000, output_rate)
    parts = []
    consumed = 0
    for size in cycle(sizes):
        if consumed == len(audio):
            break
        chunk = audio[consumed:consumed + size]
        parts.append(resampler.process(chunk))
        consumed += len(chunk)
        assert len(resampler._history) <= 1
    parts.append(resampler.process(np.empty(0), final=True))
    actual = np.concatenate(parts)
    length = (len(audio) * output_rate + 15999) // 16000
    expected = np.interp(np.arange(length) * 16000 / output_rate, np.arange(len(audio)), audio)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    with pytest.raises(RuntimeError, match="finished"):
        resampler.process(audio)


def test_audio_ring_wraparound_partial_writes_and_underrun():
    ring = AudioRingBuffer(5)
    assert ring.write(np.arange(4, dtype=np.float32)) == 4
    output = np.empty(3, dtype=np.float32)
    ring.read_into(output)
    np.testing.assert_array_equal(output, [0, 1, 2])
    assert ring.write(np.arange(4, 10, dtype=np.float32)) == 4
    output = np.empty(5, dtype=np.float32)
    ring.read_into(output)
    np.testing.assert_array_equal(output, [3, 4, 5, 6, 7])
    ring.read_into(output)
    np.testing.assert_array_equal(output, np.zeros(5))
    assert ring.underruns == 1
    assert ring.free == 5


def test_audio_callback_does_not_wait_for_writer_lock():
    ring = AudioRingBuffer(5)
    output = np.ones(5, dtype=np.float32)
    with ring._lock:
        ring.read_into(output)
    assert not output.any()
    assert ring.underruns == 1


def test_midi_scheduler_clamps_late_events_and_retains_future_events():
    scheduler = MidiScheduler()
    scheduler.put(MidiEvent(20, "note_off", note=60))
    scheduler.put(MidiEvent(1, "note_on", note=60, velocity=100))
    ready = scheduler.take(5, 10)
    assert len(ready) == 1 and ready[0].sample == 5
    assert scheduler.late_events == 1
    assert not scheduler.take(10, 20)
    assert scheduler.take(20, 30)[0].kind == "note_off"


def test_midi_scheduler_reports_overflow_instead_of_dropping_releases():
    scheduler = MidiScheduler(capacity=1)
    scheduler.put(MidiEvent(0, "note_on", note=60, velocity=100))
    scheduler.put(MidiEvent(1, "note_off", note=60))
    with pytest.raises(RuntimeError, match="overflowed"):
        scheduler.take(0, 64)


@pytest.mark.parametrize("debug,channel,startup_delay", [
    (False, None, 0), (True, None, 0), (True, 1, 0), (True, None, 2.0),
])
def test_live_runtime_uses_worker_and_cleans_up_mocked_devices(monkeypatch, debug, channel, startup_delay):
    import polyddsp.midi_instrument.live as module

    clock = [0.0]
    streams = []
    played = []
    logs = []
    applied = []
    def now():
        clock[0] += 0.001
        return clock[0]
    class Output:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.active = False
            streams.append(self)
        def __enter__(self): self.active = True; return self
        def __exit__(self, *exc): self.active = False
        def play(self):
            log_count = len(logs)
            output = np.empty((self.kwargs["blocksize"], 1), dtype=np.float32)
            self.kwargs["callback"](output, len(output), None, False)
            assert len(logs) == log_count  # no logging from the audio callback
            played.append(output)
    class Port:
        def __init__(self, callback): self.callback = callback
        def __enter__(self):
            clock[0] += startup_delay
            self.callback(SimpleNamespace(type="note_on", channel=0, note=69, velocity=100))
            return self
        def __exit__(self, *exc): pass
    class Instrument:
        sample_rate, frame_hop, sample_position = 16000, 64, 0
        released = False
        def process(self, size, events):
            applied.extend(events)
            self.sample_position += size
            return np.full(size, 0.25, dtype=np.float32)
        def release_all(self): self.released = True
    sd = SimpleNamespace(
        query_devices=lambda *args: {"default_samplerate": 48000},
        check_output_settings=lambda **kwargs: None, OutputStream=Output,
    )
    def open_input(port, callback):
        assert port == "Keyboard 0"
        return Port(callback)
    mido = SimpleNamespace(
        set_backend=lambda *args: None, open_input=open_input,
        get_input_names=lambda: ["Midi Through:Midi Through Port-0", "Keyboard 0"],
    )
    monkeypatch.setattr(module, "optional_module", lambda name: sd if name == "sounddevice" else mido)
    monkeypatch.setattr(module, "perf_counter", now)
    monkeypatch.setattr(module, "sleep", lambda seconds: streams[0].play())
    monkeypatch.setattr(module, "debug_log", lambda event, **details: logs.append((event, details)))
    instrument = Instrument()
    stats = run_live(instrument, seconds=0.025, debug=debug, channel=channel)
    assert instrument.sample_position > 0
    assert stats["output_sample_rate"] == 48000
    assert instrument.released and not streams[0].active
    assert played and all(np.isfinite(audio).all() for audio in played)
    if channel is None:
        assert len(applied) == 1 and applied[0].sample == 0
    else:
        assert not applied
    if debug:
        status = [details for event, details in logs if event == "status"][-1]
        assert status["midi_received"] == 1
        assert status["midi_accepted"] == (channel is None)
        assert status["midi_filtered"] == (channel == 1)
        assert status["model_samples"] > 0
        assert status["audio_callbacks"] > 0 and status["samples_delivered"] > 0
        assert status["interval_peak"]["playback"] == 0.25
        assert any(event == "MIDI" for event, details in logs)
    else:
        assert not logs


def test_signal_level_diagnostics_include_invalid_samples():
    from polyddsp.midi_instrument.diagnostics import signal_levels

    assert signal_levels(np.array([])) == {"peak": 0.0, "rms": 0.0, "nonfinite": 0}
    measured = signal_levels(np.array([-0.25, 0.25, np.nan, np.inf]))
    assert measured == {"peak": 0.25, "rms": 0.25, "nonfinite": 2}
