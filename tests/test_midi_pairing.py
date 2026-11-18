"""Pair MIDI by wildcard IDs rather than fixed filename decorations."""
from pathlib import Path

import pytest
import soundfile as sf
import torch
from hydra import compose, initialize_config_dir
from symusic import Note, Score, Tempo, Track

from polyddsp.preprocess import cli
from polyddsp.preprocess.ground_truth import midi_path_for


@pytest.mark.parametrize("audio_name,audio_glob,midi_name,midi_glob", [
    ("100_vocal.wav", "Vocals/*_vocal.wav", "100.mid", "MIDI/*.mid"),
    ("recording_100.wav", "Vocals/recording_*.wav", "score_100.mid", "MIDI/score_*.mid"),
    ("take_12_vocal.wav", "Vocals/take_??_vocal.wav", "12.mid", "MIDI/*.mid"),
    ("12_vocal.wav", "Vocals/[0-9][0-9]_vocal.wav", "12.mid", "MIDI/*.mid"),
    ("a_take_12.wav", "Vocals/*_take_*.wav", "a12.mid", "MIDI/*.mid"),
    ("(take)+100.wav", "Vocals/(take)+*.wav", "100.mid", "MIDI/*.mid"),
    ("100_vocal.wav", "**/*_vocal.wav", "100.mid", "**/*.mid"),
])
def test_globs_extract_shared_id(tmp_path, audio_name, audio_glob, midi_name, midi_glob):
    audio = tmp_path / "Vocals" / audio_name
    midi = tmp_path / "MIDI" / midi_name
    audio.parent.mkdir()
    midi.parent.mkdir()
    audio.touch()
    midi.touch()
    assert midi_path_for(
        audio, dataset_root=tmp_path, file_glob=audio_glob, midi_glob=midi_glob,
    ) == midi


def test_glob_pairing_rejects_ambiguous_ids(tmp_path):
    audio = tmp_path / "100_vocal.wav"
    audio.touch()
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "100.mid").touch()
    with pytest.raises(ValueError, match="ambiguous"):
        midi_path_for(
            audio, dataset_root=tmp_path, file_glob="*_vocal.wav", midi_glob="**/*.mid",
        )


def test_glob_pairing_does_not_fall_back_to_different_id(tmp_path):
    audio = tmp_path / "100_vocal.wav"
    audio.touch()
    (tmp_path / "100_vocal.mid").touch()
    with pytest.raises(FileNotFoundError, match="pairing key '100'"):
        midi_path_for(
            audio, dataset_root=tmp_path, file_glob="*_vocal.wav", midi_glob="*.mid",
        )


def test_mir_config_conversion_and_parallel_cache_check(tmp_path):
    audio = tmp_path / "Vocals" / "100_vocal.wav"
    midi = tmp_path / "MIDI" / "100.mid"
    audio.parent.mkdir()
    midi.parent.mkdir()
    sf.write(audio, torch.zeros(16000).numpy(), 16000)
    score = Score(480)
    score.tempos.append(Tempo(0, 120))
    track = Track()
    track.notes.append(Note(0, 480, 69, 100))
    score.tracks.append(track)
    score.dump_midi(midi)
    with initialize_config_dir(
        version_base=None, config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
    ):
        cfg = compose(config_name="preprocess", overrides=[
            "experiment=mir-st500", "model=ground-truth",
            f"data_root={tmp_path}", f"output_dir={tmp_path / 'cache'}", "parallel=false",
        ])
    options = cli.preprocess_options_from_cfg(cfg)
    assert cli.run_preprocess(options) == 1
    cache = options.output_dir / "Vocals/100_vocal.wav.ground_truth_v1_sr16000_hop64.f0.pt"
    blob = torch.load(cache, weights_only=True)
    assert blob["pitch"].shape == (1, 250)
    assert torch.allclose(blob["pitch"][0, :125], torch.full((125,), 440.0))
    assert list(cli._parallel_results([audio], options, "ground_truth_v1_sr16000_hop64")) == [
        (audio, False),
    ]
