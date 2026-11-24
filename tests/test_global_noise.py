"""Global-noise conditioning, independent gradients, and recurrent continuity."""
from __future__ import annotations

import pytest
import torch

from polyddsp.losses import MultiScaleSpectral
from polyddsp.model.decoder import GlobalNoiseDecoder
from polyddsp.model.polyddsp import PolyDDSP
from polyddsp.train import train_step


def _model(use_z=True, use_noise=True):
    return PolyDDSP(
        n_harmonics=4, z_dim=4, noise_bands=9, n_voices=2,
        gru_hidden=16, mlp_hidden=16, mlp_layers=1,
        use_z=use_z, use_noise=use_noise, use_reverb=False,
        global_noise=True, pitch_source="cached_basic_pitch",
    )


@pytest.mark.parametrize("use_z", [False, True])
def test_noise_ignores_voice_count_pitch_and_velocity(use_z):
    model = _model(use_z=use_z).eval()
    assert model.decoder.head.out_features == 1 + model.decoder.n_harmonics
    loudness = torch.randn(2, 12)
    z = torch.randn(2, 12, 4) if use_z else None
    excitation = torch.rand(2, 12 * 64) * 2 - 1
    reference = None
    with torch.no_grad():
        for voices in (1, 2, 5):
            pitch = torch.rand(2, voices, 12) * 400 + 100
            velocity = torch.rand_like(pitch)
            _, parts = model.synthesize(pitch, velocity, loudness, z, noise=excitation)
            assert parts["noise_mags"].shape == (2, 12, 9)
            assert parts["harm_dist"].shape == (2, voices, 12, 4)
            if reference is not None:
                assert torch.equal(parts["noise_mags"], reference["noise_mags"])
                assert torch.equal(parts["audio_noise"], reference["audio_noise"])
            reference = parts


def test_both_branches_reach_z_encoder_but_have_separate_weights():
    model = _model()
    audio = torch.randn(2, 2048) * 0.1
    z = model.z_encoder(audio)
    loudness = model.loudness(audio)
    pitch = torch.full((2, 2, 32), 220.0)
    _, parts = model._synthesise(pitch, torch.full_like(pitch, 0.7), loudness, z)
    for component, own_branch, other_branch in (
        ("audio_noise", model.noise_decoder, model.decoder),
        ("audio_harm", model.decoder, model.noise_decoder),
    ):
        loss = parts[component].square().mean()
        z_grad, own_grad, other_grad = torch.autograd.grad(
            loss, (model.z_encoder.proj.weight, own_branch.gru.weight_ih_l0,
                   other_branch.gru.weight_ih_l0),
            retain_graph=True, allow_unused=True,
        )
        assert z_grad is not None and z_grad.abs().sum() > 0
        assert own_grad is not None and own_grad.abs().sum() > 0
        assert other_grad is None


@pytest.mark.parametrize("use_z", [False, True])
def test_global_noise_state_carry_and_lookahead_match_full_sequence(use_z):
    dec = GlobalNoiseDecoder(
        z_dim=4, n_bands=9, gru_hidden=16, mlp_hidden=16, mlp_layers=1, use_z=use_z,
    ).eval()
    loudness = torch.randn(2, 19)
    z = torch.randn(2, 19, 4) if use_z else None
    with torch.no_grad():
        whole = dec(loudness, z)
        blocks, restarted = [], []
        state = None
        for start in range(0, 19, 6):
            end = min(start + 6, 19)
            ld = loudness[:, start:end + 1]
            zb = z[:, start:end + 1] if z is not None else None
            block, state = dec.forward_with_state(ld, zb, hidden=state, n_core=end - start)
            torch.testing.assert_close(block, whole[:, start:end + 1])
            blocks.append(block[:, :end - start])
            restarted.append(dec(ld, zb)[:, :end - start])
            assert state.shape == (1, 2, 16)
        torch.testing.assert_close(torch.cat(blocks, dim=1), whole)
        assert (torch.cat(restarted, dim=1) - whole).abs().max() > 1e-3
        assert not torch.allclose(whole, dec(loudness + 1, z))
        if use_z:
            assert not torch.allclose(whole, dec(loudness, z + 1))
            assert torch.equal(dec(loudness, z, z_scale=0), dec(loudness, z + 1, z_scale=0))


def test_disabled_noise_has_no_decoder_and_outputs_silence():
    model = _model(use_z=False, use_noise=False)
    pitch = torch.full((2, 2, 12), 220.0)
    mix, parts = model._synthesise(pitch, torch.ones_like(pitch), torch.zeros(2, 12), None)
    assert model.noise_decoder is None
    assert parts["noise_mags"] is None
    assert torch.count_nonzero(parts["audio_noise"]) == 0
    assert torch.equal(mix, parts["audio_harm"])


def test_zero_noise_scale_blocks_global_noise_gradient():
    model = _model(use_z=False)
    pitch = torch.full((2, 2, 12), 220.0)
    mix, parts = model._synthesise(
        pitch, torch.ones_like(pitch), torch.zeros(2, 12), None, noise_scale=0,
    )
    assert torch.equal(mix, parts["audio_harm"])
    assert not parts["audio_noise"].any()
    mix.square().mean().backward()
    for parameter in model.noise_decoder.parameters():
        assert parameter.grad is not None
        assert not parameter.grad.any()
    assert model.decoder.head.weight.grad.abs().sum() > 0


def test_training_updates_harmonic_and_global_noise_decoders():
    model = _model()
    batch = {
        "audio": torch.randn(2, 4096) * 0.1,
        "pitch": torch.full((2, 2, 64), 220.0),
        "velocity": torch.full((2, 2, 64), 0.7),
    }
    before = [decoder.head.weight.detach().clone() for decoder in (model.decoder, model.noise_decoder)]
    loss = train_step(model, batch, MultiScaleSpectral(), torch.optim.Adam(model.parameters(), lr=1e-3))
    assert torch.isfinite(loss)
    for saved, decoder in zip(before, (model.decoder, model.noise_decoder)):
        assert not torch.equal(saved, decoder.head.weight)
