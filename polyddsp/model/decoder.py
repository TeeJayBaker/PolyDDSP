"""Shared voice decoder and optional independent global noise decoder.

The default voice decoder jointly predicts amplitude, harmonic distribution,
and noise magnitudes from one GRU. Global-noise models omit its noise outputs
and use a separate decoder conditioned on mixture loudness, optional z, and
optionally the combined harmonic predictions.

Voice fold is `(B,V,T,...) → (B*V, T, ...)` so the same weights process every
voice slot. Voice identity is unstable (FIFO with eviction in `pitch.py`), so V
independent decoders would have to relearn voice-permutation invariance — wasteful.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _modified_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return 2.0 * torch.sigmoid(x).pow(math.log(10.0)) + 1e-7


def _glorot_dense(in_dim: int, out_dim: int) -> nn.Linear:
    """`nn.Linear` initialised to match TF Keras `Dense` defaults:
    `kernel_initializer='glorot_uniform'`, `bias_initializer='zeros'`.

    PyTorch's `nn.Linear` defaults are `kaiming_uniform(a=sqrt(5))` for the
    weight and a non-zero uniform for the bias (`U(-1/sqrt(in), +1/sqrt(in))`).
    The non-zero bias on the joint head's amp slot (the first output channel)
    can land at a small-but-significant negative value at init, which makes
    `_modified_sigmoid(amp_logit)` start far below 1.0 and forces the optimiser
    to climb back. DDSP doesn't have this trap because its bias is exactly 0.
    """
    layer = nn.Linear(in_dim, out_dim)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class _MLP(nn.Module):
    """Stack of (Linear → LayerNorm → LeakyReLU(0.2)) layers.

    Matches DDSP's `ddsp.nn.Fc`/`ddsp.nn.FcStack`: TF Keras `Dense` defaults to
    glorot_uniform weights + zero bias, `LayerNormalization` defaults to
    `epsilon=1e-3`, and `tf.nn.leaky_relu` defaults to `alpha=0.2`.
    """

    def __init__(self, in_dim: int, hidden: int = 512, layers: int = 3) -> None:
        super().__init__()
        seq: list[nn.Module] = []
        d = in_dim
        for _ in range(layers):
            seq += [_glorot_dense(d, hidden), nn.LayerNorm(hidden, eps=1e-3), nn.LeakyReLU(0.2)]
            d = hidden
        self.net = nn.Sequential(*seq)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _stack_voice_features(
    pitch: torch.Tensor,
    velocity: torch.Tensor | None,
    loudness: torch.Tensor,
    z: torch.Tensor | None,
) -> torch.Tensor:
    """Fold voice slots into the batch dim. Returns `(B*V, T, in_dim)`.

    `velocity` is omitted when `None` (solo case: it's identically 1.0 and an
    MLP over a constant stream just wastes ~530K params).
    """
    B, V, T = pitch.shape
    pitch_flat = pitch.reshape(B * V, T, 1)
    loud_rep = loudness.unsqueeze(1).expand(B, V, T).reshape(B * V, T, 1)
    parts = [pitch_flat]
    if velocity is not None:
        parts.append(velocity.reshape(B * V, T, 1))
    parts.append(loud_rep)
    if z is not None:
        z_dim = z.shape[-1]
        z_rep = z.unsqueeze(1).expand(B, V, T, z_dim).reshape(B * V, T, z_dim)
        parts.append(z_rep)
    return torch.cat(parts, dim=-1)


class VoiceDecoder(nn.Module):
    """Per-voice decoder with amplitude, harmonics, and optional noise outputs.

    DDSP's `RnnFcDecoder` generalised to V voices via batch fold. Inputs are
    `(B, V, T, ...)`; the decoder folds to `(B*V, T, ...)`, runs one shared
    GRU + post-MLP, and emits a single Dense head whose output is split into:

        amp_v:      (B, V, T)                  — modified-sigmoid bounded
        harm_dist:  (B, V, T, n_harmonics)     — raw logits
        noise_mags: (B, V, T, n_bands) or None when predict_noise=False

    The synthesisers (`AdditiveSynth`, `FilteredNoise`) apply their own
    activations (exp_sigmoid, normalize_harmonics, etc.) — DDSP convention.
    """

    def __init__(
        self,
        z_dim: int = 16,
        n_harmonics: int = 60,
        n_bands: int = 65,
        gru_hidden: int = 512,
        mlp_hidden: int = 512,
        mlp_layers: int = 3,
        use_z: bool = False,
        use_velocity: bool = True,
        predict_noise: bool = True,
    ) -> None:
        super().__init__()
        self.use_z = use_z
        self.z_dim = z_dim
        self.use_velocity = use_velocity
        self.n_harmonics = n_harmonics
        self.n_bands = n_bands
        self.predict_noise = predict_noise

        self.f0_mlp = _MLP(1, mlp_hidden, mlp_layers)
        if use_velocity:
            self.vel_mlp = _MLP(1, mlp_hidden, mlp_layers)
        self.loud_mlp = _MLP(1, mlp_hidden, mlp_layers)
        if use_z:
            self.z_mlp = _MLP(z_dim, mlp_hidden, mlp_layers)
        n_streams = 2 + int(use_velocity) + int(use_z)
        cat_dim = n_streams * mlp_hidden

        self.gru = nn.GRU(cat_dim, gru_hidden, batch_first=True)
        for name, p in self.gru.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
        # The post-MLP sees the GRU output concatenated with its own input
        # (residual skip), as in DDSP's `RnnFcDecoder`.
        self.post_mlp = _MLP(gru_hidden + cat_dim, mlp_hidden, mlp_layers)
        # Global-noise models only need amplitude and harmonics here.
        # DDSP's `tfkl.Dense(n_out)` defaults to glorot_uniform + zero bias;
        # PyTorch's `nn.Linear` bias defaults to a non-zero uniform, which lands
        # the amp-slot bias at a small but significant negative value on init.
        self.head = _glorot_dense(mlp_hidden, 1 + n_harmonics + (n_bands if predict_noise else 0))

    def forward(
        self,
        pitch: torch.Tensor,
        velocity: torch.Tensor,
        loudness: torch.Tensor,
        z: torch.Tensor | None,
        z_scale: float | None = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        harm, amp, noise, _ = self.forward_with_state(pitch, velocity, loudness, z, z_scale)
        return harm, amp, noise

    def forward_with_state(
        self,
        pitch: torch.Tensor,
        velocity: torch.Tensor,
        loudness: torch.Tensor,
        z: torch.Tensor | None,
        z_scale: float = 1.0,
        hidden: torch.Tensor | None = None,
        n_core: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Decode new scaled control frames and return the GRU's next state.

        n_core optionally excludes lookahead frames from the returned state,
        matching the offline renderer's existing block protocol. All supplied
        frames receive predictions; only the first n_core advance saved state.
        """
        B, V, T = pitch.shape
        n_core = T if n_core is None else n_core
        if not 1 <= n_core <= T:
            raise ValueError("n_core must select at least one supplied frame")
        vel_in = velocity if self.use_velocity else None
        feat_in = _stack_voice_features(pitch, vel_in, loudness, z if self.use_z else None)

        idx = 0
        feats = [self.f0_mlp(feat_in[..., idx:idx + 1])]
        idx += 1
        if self.use_velocity:
            feats.append(self.vel_mlp(feat_in[..., idx:idx + 1]))
            idx += 1
        feats.append(self.loud_mlp(feat_in[..., idx:idx + 1]))
        idx += 1
        if self.use_z:
            feats.append(self.z_mlp(feat_in[..., idx:]) * z_scale)
        cat = torch.cat(feats, dim=-1)

        gru_out, next_hidden = self.gru(cat[:, :n_core], hidden)
        if T > n_core:
            ahead, _ = self.gru(cat[:, n_core:], next_hidden)
            gru_out = torch.cat([gru_out, ahead], dim=1)
        post = self.post_mlp(torch.cat([cat, gru_out], dim=-1))
        head_out = self.head(post)  # (B*V, T, 1+H [+ n_bands])

        amp_v = _modified_sigmoid(head_out[..., 0]).reshape(B, V, T)
        harm_dist = head_out[..., 1:1 + self.n_harmonics].reshape(B, V, T, self.n_harmonics)
        noise_mags = (
            head_out[..., 1 + self.n_harmonics:].reshape(B, V, T, self.n_bands)
            if self.predict_noise else None
        )
        return harm_dist, amp_v, noise_mags, next_hidden


class GlobalNoiseDecoder(nn.Module):
    """Mixture conditioning → noise logits (B, T, n_bands).

    An optional MLP embeds harmonic amplitudes summed across active voices.
    Its output joins the loudness and optional z embeddings before the GRU.
    Noise predictions never feed back into harmonic decoding.
    """

    def __init__(
        self,
        z_dim: int = 16,
        n_bands: int = 65,
        gru_hidden: int = 512,
        mlp_hidden: int = 512,
        mlp_layers: int = 3,
        use_z: bool = False,
        *,
        condition_on_harmonics: bool = False,
        n_harmonics: int = 60,
        sr: int = 16_000,
    ) -> None:
        super().__init__()
        self.use_z = use_z
        self.n_bands = n_bands
        self.condition_on_harmonics = condition_on_harmonics
        self.n_harmonics = n_harmonics
        self.sr = sr
        self.loud_mlp = _MLP(1, mlp_hidden, mlp_layers)
        if use_z:
            self.z_mlp = _MLP(z_dim, mlp_hidden, mlp_layers)
        if condition_on_harmonics:
            self.harmonic_mlp = _MLP(n_harmonics, mlp_hidden, mlp_layers)
        cat_dim = (1 + int(use_z) + int(condition_on_harmonics)) * mlp_hidden
        self.gru = nn.GRU(cat_dim, gru_hidden, batch_first=True)
        for name, p in self.gru.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
        self.post_mlp = _MLP(gru_hidden + cat_dim, mlp_hidden, mlp_layers)
        self.head = _glorot_dense(mlp_hidden, n_bands)

    def combine_harmonics(
        self,
        pitch: torch.Tensor,
        harm_dist: torch.Tensor,
        amp_v: torch.Tensor,
    ) -> torch.Tensor | None:
        """Sum frame-rate harmonic amplitudes across active voices (B, T, H).

        Use the harmonic synth's activation, Nyquist masking and normalization,
        then weight by predicted voice amplitude. Harmonic indices are relative
        to each voice's f0; this is a control summary, not a waveform or FFT.
        Silent slots contribute zero, independent of their decoder predictions.
        No detach: noise losses can also train the harmonic output head.
        """
        if not self.condition_on_harmonics:
            return None
        from polyddsp.model.noise import exp_sigmoid
        from polyddsp.model.parity_ops import normalize_harmonics

        distribution = normalize_harmonics(
            exp_sigmoid(harm_dist), pitch.unsqueeze(-1), sample_rate=self.sr,
        )
        amplitudes = amp_v.unsqueeze(-1) * distribution
        return torch.where(pitch.unsqueeze(-1) > 0, amplitudes, 0.0).sum(dim=1)

    def forward(
        self,
        loudness: torch.Tensor,
        z: torch.Tensor | None,
        z_scale: float = 1.0,
        *,
        harmonic_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        noise, _ = self.forward_with_state(
            loudness, z, z_scale, harmonic_condition=harmonic_condition,
        )
        return noise

    def forward_with_state(
        self,
        loudness: torch.Tensor,
        z: torch.Tensor | None,
        z_scale: float = 1.0,
        hidden: torch.Tensor | None = None,
        n_core: int | None = None,
        *,
        harmonic_condition: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode frames, returning GRU state after the core, before lookahead."""
        count = loudness.shape[1]
        n_core = count if n_core is None else n_core
        if not 1 <= n_core <= count:
            raise ValueError("n_core must select at least one supplied frame")
        feats = [self.loud_mlp(loudness.unsqueeze(-1))]
        if self.use_z:
            feats.append(self.z_mlp(z) * z_scale)
        if self.condition_on_harmonics:
            if harmonic_condition is None or harmonic_condition.shape != (*loudness.shape, self.n_harmonics):
                raise ValueError("harmonic conditioning requires shape (batch, frames, n_harmonics)")
            feats.append(self.harmonic_mlp(harmonic_condition))
        cat = torch.cat(feats, dim=-1)
        gru_out, next_hidden = self.gru(cat[:, :n_core], hidden)
        if count > n_core:
            ahead, _ = self.gru(cat[:, n_core:], next_hidden)
            gru_out = torch.cat([gru_out, ahead], dim=1)
        post = self.post_mlp(torch.cat([cat, gru_out], dim=-1))
        return self.head(post), next_hidden
