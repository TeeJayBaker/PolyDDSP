"""Correction U-Net causality, waveform modes, gradients and streaming state."""
from dataclasses import fields, is_dataclass
from itertools import cycle

import pytest
import torch

from polyddsp.model.correction import CorrectionNetwork


def _network(residual=True, context="causal"):
    torch.manual_seed(173)
    network = CorrectionNetwork(predict_residual=residual, channels=4, context=context).eval()
    # Exercise a non-identity learned correction in every parity/causality test.
    torch.nn.init.normal_(network.output.weight, std=0.1)
    return network


def _tensors(state):
    if isinstance(state, torch.Tensor):
        yield state
    elif is_dataclass(state):
        for field in fields(state):
            yield from _tensors(getattr(state, field.name))
    elif isinstance(state, tuple):
        for value in state:
            yield from _tensors(value)


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("sizes", [(1,), (0, 3, 17, 64), (257,), (2000,)])
def test_streaming_matches_full_waveform_for_arbitrary_sample_chunks(residual, sizes):
    network = _network(residual)
    audio = torch.randn(2, 1031)
    with torch.no_grad():
        expected = network(audio)
    state, consumed, outputs = None, 0, []
    for size in cycle(sizes):
        if consumed == audio.shape[-1]:
            break
        end = min(consumed + size, audio.shape[-1])
        out, state = network.stream(audio[:, consumed:end], state)
        assert out.shape[-1] == end - consumed  # no lookahead or pending samples
        outputs.append(out)
        consumed = end
    actual = torch.cat(outputs, dim=-1)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    assert (actual - audio).abs().max() > 1e-3
    for value in _tensors(state):
        assert not value.requires_grad
        assert value.untyped_storage().nbytes() == value.numel() * value.element_size()


@pytest.mark.parametrize("residual", [False, True])
def test_output_does_not_depend_on_future_samples(residual):
    network = _network(residual)
    audio = torch.randn(2, 513)
    changed = audio.clone()
    changed[:, 67:] = torch.randn_like(changed[:, 67:]) * 10
    with torch.no_grad():
        torch.testing.assert_close(network(audio)[:, :67], network(changed)[:, :67], rtol=0, atol=0)


def test_residual_mode_is_only_an_outer_addition_and_starts_as_identity():
    audio = torch.randn(2, 31)
    residual = CorrectionNetwork(channels=4)
    assert torch.equal(residual(audio), audio)
    direct = _network(False)
    residual.load_state_dict(direct.state_dict())
    torch.testing.assert_close(residual(audio), audio + direct(audio), rtol=0, atol=0)


def test_stream_state_is_bounded_independent_and_resettable():
    network = _network()
    audio = torch.randn(2, 1025)
    first, state = network.stream(audio)
    snapshots = [value.clone() for value in _tensors(state)]
    empty, same = network.stream(audio[:, :0], state)
    assert empty.shape == (2, 0)
    torch.testing.assert_close(torch.cat([first, empty], dim=-1), network(audio))
    _, longer = network.stream(torch.randn(2, 4099), state)
    network.stream(torch.randn(2, 19), None)
    for actual, saved in zip(_tensors(state), snapshots):
        torch.testing.assert_close(actual, saved, rtol=0, atol=0)
    assert [value.shape for value in _tensors(longer)] == [value.shape for value in _tensors(state)]
    reset, _ = network.stream(audio)
    torch.testing.assert_close(first, reset, rtol=0, atol=0)
    with pytest.raises(ValueError, match="state"):
        network.stream(torch.randn(1, 10), state)


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("context", ["causal", "symmetric"])
def test_all_layers_receive_training_gradients(residual, context):
    network = CorrectionNetwork(predict_residual=residual, channels=4, context=context)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    audio = torch.randn(2, 257)
    target = torch.randn_like(audio)
    # A zero-initialized residual output opens the upstream path after step one.
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        (network(audio) - target).square().mean().backward()
        optimizer.step()
    for name, parameter in network.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("length,chunk_samples", [(19, 1), (2053, 17), (4099, 257), (1301, 5000)])
def test_symmetric_render_matches_full_waveform_across_chunk_edges(residual, length, chunk_samples):
    network = _network(residual, context="symmetric")
    audio = torch.randn(2, length)
    with torch.no_grad():
        expected = network(audio)
    actual = network.render(audio, chunk_samples=chunk_samples)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    assert network.render(audio[:, :0], chunk_samples=chunk_samples).shape == (2, 0)


def test_symmetric_context_uses_future_samples_and_rejects_incremental_calls():
    network = _network(False, context="symmetric")
    audio = torch.randn(2, 513)
    changed = audio.clone()
    changed[:, 67:] = torch.randn_like(changed[:, 67:]) * 10
    with torch.no_grad():
        before = network(audio)
        after = network(changed)
    assert (before[:, :67] - after[:, :67]).abs().max() > 1e-5
    assert not network.supports_streaming
    with pytest.raises(ValueError, match="non-streaming"):
        network.stream(audio)


@pytest.mark.parametrize("context", ["causal", "symmetric"])
@pytest.mark.parametrize("length", [0, 1, 2, 3, 7])
def test_refiner_context_preserves_short_and_odd_lengths(context, length):
    network = _network(context=context)
    audio = torch.randn(2, length)
    with torch.no_grad():
        assert network(audio).shape == audio.shape
    torch.testing.assert_close(network.render(audio, chunk_samples=3), network(audio))
