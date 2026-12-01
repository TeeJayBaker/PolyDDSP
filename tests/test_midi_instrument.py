"""Instrument adapter tests without a proprietary/user-supplied SoundFont."""
from __future__ import annotations

from itertools import cycle
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from polyddsp.midi_instrument import FluidSynthRenderer, MidiEvent, MidiInstrument
from polyddsp.midi_instrument.render_file import read_midi, render_events, render_file
from polyddsp.midi_instrument.voices import VoiceAllocator
from polyddsp.model.polyddsp import PolyDDSP


class FakeRenderer:
    """Deterministic, timestamp-aware reference synth with the production protocol."""

    def __init__(self, voices=2):
        self.sample_rate, self.n_voices = 16000, voices
        self.position = 0
        self.notes = {}
        self.bends = {}
        self.commands = []
        self.audio = []
        self.closed = False

    def note_on(self, slot, note, velocity):
        self.notes[slot] = (note, velocity)
        self.commands.append((self.position, "on", slot, note))

    def note_off(self, slot, note):
        self.notes.pop(slot, None)
        self.commands.append((self.position, "off", slot, note))

    def stop(self, slot):
        self.notes.pop(slot, None)
        self.commands.append((self.position, "stop", slot))

    def pitch_bend(self, slot, value):
        self.bends[slot] = value

    def control_change(self, slot, control, value):
        self.commands.append((self.position, "cc", slot, control, value))

    def render(self, samples):
        times = np.arange(self.position, self.position + samples) / self.sample_rate
        output = np.zeros(samples, dtype=np.float64)
        for slot, (note, velocity) in self.notes.items():
            bend = self.bends.get(slot, 0) * 2 / 8192
            hz = 440 * 2 ** ((note + bend - 69) / 12)
            output += np.sin(2 * np.pi * hz * times) * velocity / 127 * 0.1
        self.position += samples
        output = output.astype(np.float32)
        self.audio.append(output)
        return output

    def close(self):
        self.closed = True


def tiny_model(use_z=True, noise=True, reverb=True, voices=2, global_noise=False, correction=None):
    torch.manual_seed(83)
    model = PolyDDSP(
        n_voices=voices, use_z=use_z, use_noise=noise, use_reverb=reverb,
        global_noise=global_noise,
        correction_enabled=correction is not None, correction_predict_residual=bool(correction),
        n_harmonics=4, z_dim=4, reverb_len=129,
        gru_hidden=16, mlp_hidden=16, mlp_layers=1, pitch_source="cached_basic_pitch",
    ).eval()
    if model.refiner is not None:
        torch.nn.init.normal_(model.refiner.output.weight, std=0.05)
    return model


def performance_events():
    return [
        MidiEvent(0, "note_on", note=60, velocity=100),
        MidiEvent(63, "note_on", note=64, velocity=80),
        MidiEvent(64, "pitchwheel", pitch=4096),
        MidiEvent(128, "control_change", control=64, value=127),
        MidiEvent(129, "note_off", note=60),
        MidiEvent(200, "note_on", note=67, velocity=64),
        MidiEvent(257, "control_change", control=64, value=0),
        MidiEvent(300, "note_off", note=67),
    ]


def run_chunks(model, sizes):
    renderer = FakeRenderer()
    instrument = MidiInstrument(model, renderer, noise_seed=89)
    events = performance_events()
    parts = []
    for size in cycle(sizes):
        start = instrument.sample_position
        if start == 1027:
            break
        end = min(start + size, 1027)
        block_events = [event for event in events if start <= event.sample < end]
        parts.append(instrument.process(end - start, block_events))
    parts.append(instrument.finish())
    return np.concatenate(parts), renderer, instrument


@pytest.mark.parametrize("use_z,noise,reverb", [(True, True, True), (True, False, False), (False, True, True)])
@pytest.mark.parametrize("sizes", [(1,), (13, 51, 0, 197), (256,)])
@pytest.mark.parametrize("trained_voices", [1, 2])
@pytest.mark.parametrize("global_noise", [False, True])
def test_adapter_output_and_events_are_independent_of_input_chunking(use_z, noise, reverb, sizes, trained_voices, global_noise):
    model = tiny_model(use_z, noise, reverb, voices=trained_voices, global_noise=global_noise)
    expected, reference_renderer, _ = run_chunks(model, (1027,))
    actual, renderer, instrument = run_chunks(model, sizes)
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
    assert renderer.commands == reference_renderer.commands
    assert len(actual) == 1088 + (128 if reverb else 0)
    assert instrument.sample_position == renderer.position == 1088
    assert len(instrument._loudness_state.audio_buffer[0]) < 512


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("trained_voices", [1, 2])
def test_corrected_midi_playback_is_independent_of_callback_boundaries(residual, trained_voices):
    model = tiny_model(voices=trained_voices, global_noise=True, correction=residual)
    expected, _, _ = run_chunks(model, (1027,))
    actual, _, instrument = run_chunks(model, (13, 51, 0, 197))
    assert instrument.synth.refiner is model.refiner
    assert instrument._synthesis_state.correction is not None
    assert len(actual) == 1088 + 128
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("trained_voices", [1, 2])
def test_ten_playback_voices_share_one_reference_feature_stream(monkeypatch, trained_voices):
    model = tiny_model(noise=False, voices=trained_voices)
    weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    renderer = FakeRenderer(voices=10)
    calls = {"loudness": [], "z": []}

    def capture_stream(module, tag):
        original = module.stream
        def stream(audio, state):
            calls[tag].append(tuple(audio.shape))
            return original(audio, state)
        monkeypatch.setattr(module, "stream", stream)

    capture_stream(model.loudness, "loudness")
    capture_stream(model.z_encoder, "z")
    with MidiInstrument(model, renderer) as instrument:
        events = [MidiEvent(0, "note_on", note=48 + voice, velocity=100) for voice in range(10)]
        audio = np.concatenate([instrument.process(1280, events), instrument.finish(include_tail=False)])
        assert calls == {"loudness": [(1, 1280)], "z": [(1, 1280)]}
        assert instrument._z_state.hidden.shape[1] == 1
        assert instrument._synthesis_state.hidden.shape[1] == 10
        assert instrument._synthesis_state.reverb.history.shape[0] == 1
        assert instrument.synth.decoder is model.decoder
        assert instrument.synth.reverb is model.reverb
        pitch, velocity = instrument.allocator.snapshot()
        assert np.count_nonzero(pitch) == 10
        reference = torch.from_numpy(np.concatenate(renderer.audio)).unsqueeze(0)
        frames = reference.shape[-1] // model.frame_hop
        with torch.no_grad():
            expected, _ = model.synthesize(
                torch.from_numpy(pitch).reshape(1, 10, 1).expand(1, 10, frames),
                torch.from_numpy(velocity).reshape(1, 10, 1).expand(1, 10, frames),
                model.loudness(reference), model.z_encoder(reference),
            )
        np.testing.assert_allclose(audio, expected[0].numpy(), rtol=2e-4, atol=2e-5)
    assert renderer.closed
    assert model.n_voices == trained_voices
    assert model.decoder.use_velocity == (trained_voices > 1)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, weights[name], rtol=0, atol=0)


def test_expanded_mono_playback_has_no_noise_from_inactive_slots(monkeypatch):
    model = tiny_model(voices=1, reverb=False)
    original = model.noise_synth.stream
    noise = []

    def capture(*args, **kwargs):
        output, state = original(*args, **kwargs)
        noise.append(output.clone())
        return output, state

    monkeypatch.setattr(model.noise_synth, "stream", capture)
    with MidiInstrument(model, FakeRenderer(voices=10), noise_seed=17) as instrument:
        instrument.process(256, [MidiEvent(0, "note_on", note=69, velocity=100)])
        instrument.process(256)
        assert noise[0][0].abs().max() > 0
        assert not torch.cat(noise, dim=-1)[1:].any()
        instrument.release_all()
        instrument.process(256)  # drain the active slot's remaining FIR overlap
        instrument.process(256)
        assert not noise[-1].any()


def test_expanded_mono_noise_gate_preserves_normal_checkpoint_playback():
    model = tiny_model(voices=1)
    with MidiInstrument(model, FakeRenderer(voices=1)) as instrument:
        assert not instrument.synth.gate_inactive_noise
    with MidiInstrument(tiny_model(voices=2), FakeRenderer(voices=10)) as instrument:
        assert not instrument.synth.gate_inactive_noise


def test_expanded_mono_global_noise_uses_one_stream_and_no_voice_gate():
    model = tiny_model(voices=1, global_noise=True)
    with MidiInstrument(model, FakeRenderer(voices=10), noise_seed=17) as instrument:
        instrument.process(256, [MidiEvent(0, "note_on", note=69, velocity=100)])
        state = instrument._synthesis_state
        assert not instrument.synth.gate_inactive_noise
        assert state.hidden.shape[1] == 10
        assert state.noise_hidden.shape[1] == 1
        assert state.noise.overlap.shape[0] == 1
        assert np.isfinite(instrument.finish()).all()


def test_reference_features_match_offline_and_only_model_audio_is_returned(monkeypatch):
    model = tiny_model(noise=False, reverb=False)
    def no_transcription(*args, **kwargs):
        raise AssertionError("MIDI must not call AMT")
    monkeypatch.setattr(model.pitch_encoder, "forward", no_transcription)
    renderer = FakeRenderer()
    instrument = MidiInstrument(model, renderer)
    controls = []
    original = instrument.synth.process
    def capture(pitch, velocity, loudness, z, state):
        controls.append((pitch.clone(), velocity.clone(), loudness.clone(), z.clone()))
        return original(pitch, velocity, loudness, z, state)
    monkeypatch.setattr(instrument.synth, "process", capture)
    parts = [instrument.process(1280, performance_events()), instrument.finish(include_tail=False)]
    proxy = torch.from_numpy(np.concatenate(renderer.audio)).unsqueeze(0)
    pitch, velocity, loudness, z = controls[0]
    with torch.no_grad():
        torch.testing.assert_close(loudness, model.loudness(proxy))
        torch.testing.assert_close(z, model.z_encoder(proxy))
        expected, _ = model.synthesize(pitch, velocity, loudness, z)
    actual = np.concatenate(parts)
    np.testing.assert_allclose(actual, expected[0].numpy(), rtol=2e-4, atol=2e-5)
    assert np.max(np.abs(actual - proxy[0].numpy())) > 1e-3


def test_debug_features_identify_signal_stages_without_changing_output():
    model = tiny_model()
    reference = MidiInstrument(model, FakeRenderer(), noise_seed=17)
    instrument = MidiInstrument(model, FakeRenderer(), noise_seed=17)
    instrument.debug = True
    events = [MidiEvent(0, "note_on", note=69, velocity=100)]
    expected = reference.process(256, events)
    actual = instrument.process(256, events)
    np.testing.assert_array_equal(actual, expected)
    measured = instrument.last_diagnostics
    assert measured["active_voices"] == 1 and measured["pitch_hz"] == [440.0]
    assert measured["control_frames"] == 4
    assert measured["model_samples"] == len(actual)
    assert measured["reference"]["peak"] > 0
    assert measured["model"]["peak"] == pytest.approx(float(np.abs(actual).max()))
    assert measured["reference"]["nonfinite"] == measured["model"]["nonfinite"] == 0
    assert measured["z"]["nonfinite"] == 0 and measured["loudness_range"] is not None
    assert not reference.last_diagnostics


def test_event_on_hop_boundary_belongs_to_next_control_frame(monkeypatch):
    instrument = MidiInstrument(tiny_model(noise=False, reverb=False), FakeRenderer())
    captured = []
    original = instrument.synth.process
    def capture(pitch, *args):
        captured.append(pitch.clone())
        return original(pitch, *args)
    monkeypatch.setattr(instrument.synth, "process", capture)
    instrument.process(128, [MidiEvent(64, "note_on", note=69, velocity=127)])
    instrument.process(64, [MidiEvent(128, "note_off", note=69)])
    assert captured[0][0, 0].tolist() == [0.0, 440.0]
    assert captured[1][0, 0, 0] == 0
    assert (64, "on", 0, 69) in instrument.renderer.commands
    assert (128, "off", 0, 69) in instrument.renderer.commands


def test_voice_sustain_pitch_bend_and_quietest_voice_stealing():
    renderer = FakeRenderer()
    voices = VoiceAllocator(renderer)
    for event in performance_events()[:7]:
        voices.handle(event)
    pitch, velocity = voices.snapshot()
    assert pitch[0] == 0  # pedal release freed the sustained C
    assert pitch[1] == pytest.approx(440 * 2 ** ((68 - 69) / 12))  # G plus one-semitone bend
    assert velocity[1] == pytest.approx(64 / 127)
    assert [v.note if v else None for v in voices.voices] == [None, 67]
    assert sum(command[1] == "stop" for command in renderer.commands) == 3
    voices.all_notes_off()
    assert not voices.snapshot()[0].any()
    assert not renderer.notes


def test_same_note_on_different_channels_and_retrigger():
    voices = VoiceAllocator(FakeRenderer())
    voices.handle(MidiEvent(0, "note_on", channel=0, note=60, velocity=100))
    voices.handle(MidiEvent(0, "note_on", channel=1, note=60, velocity=80))
    voices.handle(MidiEvent(1, "note_on", channel=0, note=60, velocity=90))
    assert len([v for v in voices.voices if v]) == 2
    voices.handle(MidiEvent(2, "note_on", channel=0, note=60, velocity=0))
    assert voices.voices[0] is None
    assert voices.voices[1].channel == 1
    voices.handle(MidiEvent(3, "control_change", channel=1, control=120))
    assert not voices.snapshot()[0].any()


def test_adapter_rejects_out_of_interval_events_and_ends_cleanly():
    renderer = FakeRenderer()
    with MidiInstrument(tiny_model(), renderer) as instrument:
        assert instrument.process(0).size == 0
        with pytest.raises(ValueError, match="interval"):
            instrument.process(64, [MidiEvent(64, "note_on", note=60, velocity=100)])
        assert instrument.sample_position == 0
        instrument.process(1, [MidiEvent(0, "note_on", note=60, velocity=100)])
        instrument.release_all()
        assert instrument.finish(include_tail=False).shape == (64,)
        with pytest.raises(RuntimeError, match="finished"):
            instrument.process(64)
    assert renderer.closed


class NativeSynth:
    def __init__(self, **kwargs):
        self.settings = kwargs
        self.selected = []
        self.ccs = []
        self.deleted = False

    def start(self):
        raise AssertionError("reference synth must never start an audio device")

    def sfload(self, path): return 1
    def program_select(self, channel, sfid, bank, preset):
        self.selected.append((channel, sfid, bank, preset))
        return 0
    def cc(self, channel, controller, value): self.ccs.append((channel, controller, value))
    def noteon(self, channel, note, velocity): pass
    def noteoff(self, channel, note): pass
    def pitch_bend(self, channel, value): pass
    def get_samples(self, samples): return np.tile(np.array([32767, -32768], dtype=np.int16), samples)
    def delete(self): self.deleted = True


def test_fluidsynth_wrapper_is_headless_and_normalizes_stereo(tmp_path, monkeypatch):
    import polyddsp.midi_instrument.renderer as module

    native = NativeSynth()
    monkeypatch.setattr(module, "import_module", lambda name: SimpleNamespace(Synth=lambda **kwargs: native))
    patch = tmp_path / "guitar.sf2"
    patch.touch()
    renderer = FluidSynthRenderer(patch, 16000, 10, preset=24)
    assert [selection[0] for selection in native.selected] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
    assert (0, 6, 2) in native.ccs  # bend range explicitly set to two semitones
    renderer.note_on(0, 60, 127)
    np.testing.assert_array_equal(renderer.render(3), np.full(3, -1 / 65536, dtype=np.float32))
    assert renderer.render(0).size == 0
    renderer.close()
    assert native.deleted
    with pytest.raises(RuntimeError, match="closed"):
        renderer.render(1)


def test_renderer_reports_missing_native_library_and_failed_patch(tmp_path, monkeypatch):
    import polyddsp.midi_instrument.renderer as module

    patch = tmp_path / "guitar.sf2"
    patch.touch()
    def unavailable(name): raise ImportError("no native library")
    monkeypatch.setattr(module, "import_module", unavailable)
    with pytest.raises(RuntimeError, match="native FluidSynth") as error:
        FluidSynthRenderer(patch, 16000, 2)
    assert "ImportError: no native library" in str(error.value)
    assert "HOMEBREW_PREFIX" in str(error.value)
    native = NativeSynth()
    native.sfload = lambda path: -1
    monkeypatch.setattr(module, "import_module", lambda name: SimpleNamespace(Synth=lambda **kwargs: native))
    with pytest.raises(RuntimeError, match="could not load"):
        FluidSynthRenderer(patch, 16000, 2)
    assert native.deleted


def test_missing_soundfont_preset_has_actionable_error_and_releases_native_synth(tmp_path, monkeypatch):
    import polyddsp.midi_instrument.renderer as module

    native = NativeSynth()
    native.program_select = lambda *args: -1
    monkeypatch.setattr(module, "import_module", lambda name: SimpleNamespace(Synth=lambda **kwargs: native))
    patch = tmp_path / "guitar.sf2"
    patch.touch()
    with pytest.raises(RuntimeError, match="--preset 0"):
        FluidSynthRenderer(patch, 16000, 2)
    assert native.deleted


def test_midi_file_tempo_changes_and_channel_filter(tmp_path):
    mido = pytest.importorskip("mido")
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.extend([
        mido.MetaMessage("set_tempo", tempo=500000),
        mido.Message("program_change", program=99),
        mido.Message("note_on", note=60, velocity=100),
        mido.MetaMessage("set_tempo", tempo=1000000, time=480),
        mido.Message("note_off", note=60, time=480),
        mido.MetaMessage("end_of_track", time=240),
    ])
    path = tmp_path / "tempo.mid"
    midi.save(path)
    events, end = read_midi(path, 16000)
    assert [(event.kind, event.sample) for event in events] == [("note_on", 0), ("note_off", 24000)]
    assert end == 32000
    assert read_midi(path, 16000, channel=1) == ([], 32000)


def test_midi_file_render_writes_model_only_float_wav(tmp_path):
    mido = pytest.importorskip("mido")
    midi = mido.MidiFile()
    midi.tracks.append(mido.MidiTrack([
        mido.Message("note_on", note=60, velocity=100),
        mido.Message("note_off", note=60, time=6),
    ]))
    source, target = tmp_path / "input.mid", tmp_path / "output.wav"
    midi.save(source)
    with MidiInstrument(tiny_model(noise=False, reverb=False), FakeRenderer()) as instrument:
        count = render_file(instrument, source, target, release_seconds=0.004)
    audio, rate = sf.read(target)
    assert count == len(audio) == 192
    assert rate == 16000
    assert sf.info(target).subtype == "FLOAT"
    assert np.isfinite(audio).all()
    with MidiInstrument(tiny_model(), FakeRenderer()) as instrument:
        with pytest.raises(FileExistsError):
            render_file(instrument, source, target)


def test_file_replay_includes_release_interval():
    with MidiInstrument(tiny_model(noise=False, reverb=False), FakeRenderer()) as instrument:
        audio = np.concatenate(list(render_events(
            instrument, [MidiEvent(0, "note_on", note=69, velocity=100)], 128,
            block_frames=1, release_seconds=0.004, include_tail=False,
        )))
        assert audio.shape == (192,)
        assert not instrument.allocator.snapshot()[0].any()
