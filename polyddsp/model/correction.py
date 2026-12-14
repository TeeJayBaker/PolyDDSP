"""Waveform U-Net with explicit causal or symmetric temporal context."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ConvState:
    history: torch.Tensor
    phase: int


@dataclass(frozen=True)
class UpsampleState:
    last: torch.Tensor
    phase: int


@dataclass(frozen=True)
class CorrectionState:
    stem: ConvState
    encoders: tuple[ConvState, ...]
    bottleneck: tuple[ConvState, ...]
    upsamplers: tuple[UpsampleState, ...]
    decoders: tuple[ConvState, ...]


class _TemporalConv(nn.Module):
    def __init__(
        self, inputs: int, outputs: int, kernel_size: int = 7, *,
        stride: int = 1, dilation: int = 1, groups: int = 1, context: str = "causal",
    ) -> None:
        super().__init__()
        self.history_size = dilation * (kernel_size - 1)
        self.context = context
        self.conv = nn.Conv1d(inputs, outputs, kernel_size, stride=stride, dilation=dilation, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == 0:
            return x.new_empty(x.shape[0], self.conv.out_channels, 0)
        left = self.history_size if self.context == "causal" else self.history_size // 2
        return self.conv(F.pad(x, (left, self.history_size - left)))

    def stream(self, x: torch.Tensor, state: ConvState | None = None) -> tuple[torch.Tensor, ConvState]:
        if self.context != "causal":
            raise ValueError("symmetric refiner context requires non-streaming rendering")
        batch, channels, count = x.shape
        stride = self.conv.stride[0]
        if state is None:
            history = x.new_zeros(batch, channels, self.history_size)
            phase = 0
        else:
            history, phase = state.history, state.phase
            if (history.shape != (batch, channels, self.history_size)
                    or history.device != x.device or history.dtype != x.dtype
                    or not 0 <= phase < stride):
                raise ValueError("state does not match this correction convolution")
        if count == 0:
            return x.new_empty(batch, self.conv.out_channels, 0), ConvState(history, phase)
        buffered = torch.cat([history, x], dim=-1)
        offset = (-phase) % stride
        # Strided convolutions must keep their global sample lattice when a
        # callback cuts through a stride. A chunk can produce no coarse frame.
        out = (self.conv(buffered[..., offset:]) if count > offset
               else x.new_empty(batch, self.conv.out_channels, 0))
        keep = buffered[..., -self.history_size:] if self.history_size else buffered[..., :0]
        return out, ConvState(keep.clone(), (phase + count) % stride)


class _SeparableBlock(nn.Module):
    def __init__(
        self, inputs: int, outputs: int, *, stride: int = 1, dilation: int = 1, context: str = "causal",
    ) -> None:
        super().__init__()
        self.temporal = _TemporalConv(
            inputs, inputs, stride=stride, dilation=dilation, groups=inputs, context=context,
        )
        self.project = nn.Conv1d(inputs, outputs, 1)
        self.activation = nn.LeakyReLU(0.2)

    def _project(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == 0:
            return x.new_empty(x.shape[0], self.project.out_channels, 0)
        return self.activation(self.project(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._project(self.temporal(x))

    def stream(self, x: torch.Tensor, state: ConvState | None = None) -> tuple[torch.Tensor, ConvState]:
        out, state = self.temporal.stream(x, state)
        return self._project(out), state


def _upsample_stream(
    x: torch.Tensor, count: int, state: UpsampleState | None = None,
) -> tuple[torch.Tensor, UpsampleState]:
    """Hold each coarse sample for two fine samples, with no future input.

    An odd callback boundary can need the previous call's last coarse sample.
    Only that sample and the fine-grid parity need to persist.
    """
    if state is None:
        last = x.new_zeros(x.shape[0], x.shape[1], 1)
        phase = 0
    else:
        last, phase = state.last, state.phase
        if (last.shape != (*x.shape[:2], 1) or last.device != x.device
                or last.dtype != x.dtype or phase not in (0, 1)):
            raise ValueError("state does not match this correction upsampler")
    expected = (count + 1 - phase) // 2
    if x.shape[-1] != expected:
        raise ValueError("correction encoder and decoder sample grids lost alignment")
    out = x.repeat_interleave(2, dim=-1)
    if phase:
        out = torch.cat([last, out], dim=-1)
    if x.shape[-1]:
        last = x[..., -1:].clone()
    return out[..., :count], UpsampleState(last, (phase + count) % 2)


class CorrectionNetwork(nn.Module):
    """Three-scale mono waveform U-Net, after the summed synth and reverb.

    Default widths are 16/32/64 with two stride-2 encoder stages, five dilated
    bottleneck blocks (1/2/4/8/16), and two decoder stages with concatenated
    encoder skips. Depthwise temporal convolutions limit compute. Activations
    are LeakyReLU(0.2); there is no normalization over time. Context selects
    trailing (causal) or centered (symmetric) convolution windows. Both choices
    have the same parameters and preserve the input length.

    Upsampling holds each coarse feature for two fine samples. In causal mode,
    together with full-rate skips this emits exactly one output sample per input
    sample, including short/odd callbacks, with no added lookahead. All history
    is caller-owned. No mutable per-stream buffers live in weights. Symmetric
    mode uses future input and is available through forward/render only.

    predict_residual selects x + U(x) versus U(x). Residual mode initializes
    its final projection to zero for an exact initial identity. Direct mode
    uses a learned, unconstrained signed waveform output with normal init.
    """

    def __init__(self, predict_residual: bool = True, channels: int = 16, *, context: str = "causal") -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("correction channels must be positive")
        if context not in ("causal", "symmetric"):
            raise ValueError("refiner context must be causal or symmetric")
        self.context = context
        self.predict_residual = predict_residual
        self.stem = _TemporalConv(1, channels, context=context)
        self.activation = nn.LeakyReLU(0.2)
        self.encoders = nn.ModuleList([
            _SeparableBlock(channels, 2 * channels, stride=2, context=context),
            _SeparableBlock(2 * channels, 4 * channels, stride=2, context=context),
        ])
        self.bottleneck = nn.ModuleList([
            _SeparableBlock(4 * channels, 4 * channels, dilation=d, context=context) for d in (1, 2, 4, 8, 16)
        ])
        self.decoders = nn.ModuleList([
            _SeparableBlock(6 * channels, 2 * channels, context=context),
            _SeparableBlock(3 * channels, channels, context=context),
        ])
        self.output = nn.Conv1d(channels, 1, 1)
        nn.init.zeros_(self.output.bias)
        if predict_residual:
            nn.init.zeros_(self.output.weight)

    @property
    def supports_streaming(self) -> bool:
        return self.context == "causal"

    @property
    def _render_halo(self) -> int:
        """Conservative receptive-field bound, rounded onto the encoder lattice.

        Include the hold upsampler's possible left shift. Bounding both sides
        by the whole receptive span avoids relying on a hand-tuned crop margin.
        """
        span, jump = self.stem.history_size, 1
        for block in self.encoders:
            span += block.temporal.history_size * jump
            jump *= block.temporal.conv.stride[0]
        alignment = jump
        for block in self.bottleneck:
            span += block.temporal.history_size * jump
        for block in self.decoders:
            jump //= 2
            span += (block.temporal.history_size + 1) * jump
        return ((span + alignment - 1) // alignment) * alignment

    @torch.no_grad()
    def render(self, audio: torch.Tensor, *, chunk_samples: int) -> torch.Tensor:
        """Bound activation memory while matching full-clip forward processing.

        Causal context carries state. Symmetric context recomputes a surrounding
        halo and keeps only the core. Slice starts stay on the global stride
        lattice, including when the requested core size is odd. At recording
        boundaries, let each layer apply its own padding just as forward does.
        """
        self._validate(audio)
        if chunk_samples < 1:
            raise ValueError("chunk_samples must be positive")
        output = torch.empty_like(audio)
        state = None
        alignment = 2 ** len(self.encoders)
        halo = self._render_halo
        for start in range(0, audio.shape[-1], chunk_samples):
            end = min(start + chunk_samples, audio.shape[-1])
            if self.supports_streaming:
                output[:, start:end], state = self.stream(audio[:, start:end], state)
            else:
                left = max(0, start - halo)
                left -= left % alignment
                right = min(audio.shape[-1], end + halo)
                block = self(audio[:, left:right])
                output[:, start:end] = block[:, start - left:end - left]
        return output

    def _validate(self, audio: torch.Tensor) -> None:
        if audio.ndim != 2:
            raise ValueError("correction audio must have shape (batch, samples)")
        if audio.device != self.output.weight.device or audio.dtype != self.output.weight.dtype:
            raise ValueError("correction audio must match the weights' device and dtype")

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        self._validate(audio)
        if audio.shape[-1] == 0:
            return audio.clone()
        x = self.activation(self.stem(audio.unsqueeze(1)))
        skips = [x]
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
        for block in self.bottleneck:
            x = x + block(x)
        for decoder, skip in zip(self.decoders, reversed(skips[:-1])):
            x = x.repeat_interleave(2, dim=-1)[..., :skip.shape[-1]]
            x = decoder(torch.cat([x, skip], dim=1))
        prediction = self.output(x).squeeze(1)
        return audio + prediction if self.predict_residual else prediction

    @torch.no_grad()
    def stream(
        self, audio: torch.Tensor, state: CorrectionState | None = None,
    ) -> tuple[torch.Tensor, CorrectionState]:
        """Process new samples without padding the end or restarting any layer.

        None resets a stream. Empty calls are accepted. There is no pending
        output to flush: feed any upstream reverb tail before discarding state.
        """
        if not self.supports_streaming:
            raise ValueError("symmetric refiner context requires non-streaming rendering")
        self._validate(audio)
        if state is not None and (
            len(state.encoders) != len(self.encoders) or len(state.bottleneck) != len(self.bottleneck)
            or len(state.decoders) != len(self.decoders) or len(state.upsamplers) != len(self.decoders)
        ):
            raise ValueError("state does not match this correction network")
        x, stem_state = self.stem.stream(audio.unsqueeze(1), None if state is None else state.stem)
        x = self.activation(x)
        skips = [x]
        encoder_states, bottleneck_states, upsampler_states, decoder_states = [], [], [], []
        for index, encoder in enumerate(self.encoders):
            x, carry = encoder.stream(x, None if state is None else state.encoders[index])
            encoder_states.append(carry)
            skips.append(x)
        for index, block in enumerate(self.bottleneck):
            update, carry = block.stream(x, None if state is None else state.bottleneck[index])
            x = x + update
            bottleneck_states.append(carry)
        for index, (decoder, skip) in enumerate(zip(self.decoders, reversed(skips[:-1]))):
            x, carry = _upsample_stream(x, skip.shape[-1], None if state is None else state.upsamplers[index])
            upsampler_states.append(carry)
            x, carry = decoder.stream(torch.cat([x, skip], dim=1), None if state is None else state.decoders[index])
            decoder_states.append(carry)
        prediction = self.output(x).squeeze(1) if x.shape[-1] else audio[:, :0].clone()
        output = audio + prediction if self.predict_residual else prediction
        return output, CorrectionState(
            stem_state, tuple(encoder_states), tuple(bottleneck_states),
            tuple(upsampler_states), tuple(decoder_states),
        )
