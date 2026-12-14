"""Live instrument startup: explicit assets, checkpoint validation, automatic input."""
from types import SimpleNamespace

import pytest

from polyddsp.midi_instrument import live


@pytest.mark.parametrize("ports, requested, expected", [
    (["Keyboard"], None, "Keyboard"),
    (["Midi Through:Midi Through Port-0", "Keyboard"], None, "Keyboard"),
    (["Keyboard A", "Keyboard B"], None, "Keyboard A"),
    (["Keyboard A", "Keyboard B"], "Keyboard B", "Keyboard B"),
    (["Midi Through:Midi Through Port-0"], "Midi Through:Midi Through Port-0", "Midi Through:Midi Through Port-0"),
])
def test_auto_input_selection_and_explicit_override(ports, requested, expected):
    assert live.select_midi_port(SimpleNamespace(get_input_names=lambda: ports), requested) == expected


@pytest.mark.parametrize("ports", [[], ["Midi Through:Midi Through Port-0"]])
def test_missing_controller_has_actionable_error(ports):
    with pytest.raises(RuntimeError, match="Connect a MIDI controller"):
        live.select_midi_port(SimpleNamespace(get_input_names=lambda: ports))


def test_unavailable_requested_port_reports_available_inputs():
    with pytest.raises(ValueError, match="Keyboard A"):
        live.select_midi_port(SimpleNamespace(get_input_names=lambda: ["Keyboard A"]), "Keyboard B")


@pytest.mark.parametrize("debug", [False, True])
def test_positional_model_and_soundfont_start_playback(monkeypatch, debug):
    calls = {}
    class Instrument:
        def __enter__(self): return self
        def __exit__(self, *exc): calls["closed"] = True
    def make(args):
        calls["ckpt"], calls["soundfont"] = args.ckpt, args.soundfont
        return Instrument()
    def run(instrument, **kwargs):
        calls["playback"] = kwargs
        return {}
    monkeypatch.setattr(live, "make_instrument", make)
    monkeypatch.setattr(live, "run_live", run)
    live.main(["run/best.pt", "--soundfont", "guitar.sf2"] + (["--debug"] if debug else []))
    assert calls["ckpt"] == "run/best.pt" and calls["soundfont"] == "guitar.sf2"
    assert calls["playback"]["midi_port"] is None
    assert calls["playback"]["audio_device"] is None
    assert calls["playback"]["debug"] is debug
    assert calls["closed"]


@pytest.mark.parametrize("args", [
    ["run/best.pt"], ["--soundfont", "guitar.sf2"],
    ["run/best.pt", "--ckpt", "other.pt", "--soundfont", "guitar.sf2"],
])
def test_cli_requires_both_assets_and_one_model_argument(args, monkeypatch):
    monkeypatch.setattr(live, "make_instrument", lambda args: pytest.fail("must reject before loading"))
    with pytest.raises(SystemExit) as exc:
        live.main(args)
    assert exc.value.code == 2


def test_streaming_rejection_is_clean_and_precedes_playback(monkeypatch, capsys):
    from polyddsp.midi_instrument._cli import make_instrument
    def reject(*args, **kwargs):
        assert kwargs["require_streaming"] is True
        raise ValueError("Checkpoint is not a verified streaming model")
    monkeypatch.setattr("polyddsp.infer.load_run", reject)
    monkeypatch.setattr(live, "make_instrument", make_instrument)
    monkeypatch.setattr(live, "run_live", lambda *a, **kw: pytest.fail("must reject before playback"))
    with pytest.raises(SystemExit) as exc:
        live.main(["old.pt", "--soundfont", "guitar.sf2"])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "not a verified streaming model" in error and "Traceback" not in error


@pytest.mark.parametrize("variant", ["nonstreaming", "non_streaming"])
@pytest.mark.parametrize("context,enabled", [("causal", False), ("causal", True), ("symmetric", True)])
def test_midi_cli_rejects_nonstreaming_checkpoint_before_loading_assets(
    tmp_path, monkeypatch, capsys, variant, context, enabled,
):
    import torch
    from omegaconf import OmegaConf
    from polyddsp.midi_instrument._cli import make_instrument

    checkpoint = tmp_path / "best.pt"
    # Even a stale streaming marker must not allow a nonstreaming variant.
    torch.save({"model": {}, "streaming_version": 1}, checkpoint)
    OmegaConf.save(OmegaConf.create({"model": {
        "variant": variant, "refiner": {"context": context, "enabled": enabled},
    }}), tmp_path / "config.yaml")
    monkeypatch.setattr(live, "make_instrument", make_instrument)
    monkeypatch.setattr(
        "polyddsp.midi_instrument.renderer.FluidSynthRenderer",
        lambda *a, **kw: pytest.fail("must reject before loading SoundFont"),
    )
    monkeypatch.setattr(live, "run_live", lambda *a, **kw: pytest.fail("must reject before playback"))
    with pytest.raises(SystemExit) as error:
        live.main([str(checkpoint), "--soundfont", "unused.sf2"])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "Nonstreaming model cannot be used with polyddsp-midi" in message
    assert "Traceback" not in message


@pytest.mark.parametrize("trained_voices,voices,requested_threads,expected_threads", [
    (1, None, 0, 1), (1, 8, 0, 4), (2, 4, 0, 4), (1, 8, 1, 1),
])
def test_playback_voice_override_preserves_checkpoint_architecture(
    monkeypatch, trained_voices, voices, requested_threads, expected_threads,
):
    import argparse
    from polyddsp.midi_instrument import _cli, renderer

    model = SimpleNamespace(n_voices=trained_voices, sr=16000)
    monkeypatch.setattr("polyddsp.infer.load_run", lambda *a, **kw: (model, None))
    captured = {}
    threads = []
    monkeypatch.setattr(_cli.os, "sched_getaffinity", lambda _: {0, 1, 2, 3}, raising=False)
    monkeypatch.setattr("torch.set_num_threads", threads.append)
    def render(soundfont, sample_rate, count, **kwargs):
        captured.update(voices=count)
        return SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(renderer, "FluidSynthRenderer", render)
    def instrument(loaded_model, reference, **kwargs):
        assert loaded_model is model and model.n_voices == trained_voices
        captured.update(kwargs)
        return captured
    monkeypatch.setattr("polyddsp.midi_instrument.engine.MidiInstrument", instrument)
    parser = argparse.ArgumentParser()
    _cli.add_model_arguments(parser)
    args = parser.parse_args(["--ckpt", "best.pt", "--soundfont", "voice.sf2", "--threads", str(requested_threads)] +
                             ([] if voices is None else ["--voices", str(voices)]))
    _cli.make_instrument(args)
    assert captured["voices"] == (trained_voices if voices is None else voices)
    assert threads[-1] == expected_threads


@pytest.mark.parametrize("voices", [0, -1, 256])
def test_invalid_voice_override_rejected_before_loading(monkeypatch, voices, capsys):
    monkeypatch.setattr("polyddsp.infer.load_run", lambda *a, **kw: pytest.fail("must validate before loading"))
    with pytest.raises(SystemExit) as error:
        live.main(["best.pt", "--soundfont", "voice.sf2", "--voices", str(voices)])
    assert error.value.code == 2
    assert "voices must be" in capsys.readouterr().err
