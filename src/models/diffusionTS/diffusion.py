import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange, reduce, repeat
from equinox import nn
from jaxtyping import Array, PRNGKeyArray, PyTree

from .model_utils import AdaLayerNorm, Conv_MLP, LearnablePosEncoding, series_decomp


class TrendBlock(eqx.Module):
    conv1: nn.Conv1d
    conv2: nn.Conv1d
    poly_space: Array = eqx.field(static=True)
    act: Callable = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        in_feat: int,
        out_feat: int,
        act: Callable,
        *,
        key: PRNGKeyArray,
    ):
        trend_poly = 3
        k1, k2 = jax.random.split(key)
        self.conv1 = nn.Conv1d(
            in_channels=in_dim,
            out_channels=trend_poly,
            kernel_size=3,
            padding=1,
            key=k1,
        )
        self.conv2 = nn.Conv1d(
            in_channels=in_feat,
            out_channels=out_feat,
            kernel_size=3,
            padding=1,
            stride=1,
            key=k2,
        )

        self.act = act

        lin_space = jnp.arange(1, out_dim + 1, 1) / (out_dim + 1)

        self.poly_space = jax.lax.stop_gradient(
            jnp.stack([lin_space ** float(p + 1) for p in range(trend_poly)], axis=0)
        )

    def __call__(self, x: Array) -> Array:
        x = self.conv1(x)
        x = self.act(x).T
        x = self.conv2(x)  # .T
        trend_vals = jnp.matmul(x, self.poly_space)
        return trend_vals.T


class MovingBlock(eqx.Module):
    decomp: series_decomp

    def __init__(self, out_dim: int):
        size = max(min(int(out_dim / 4), 24), 4)

        self.decomp = series_decomp(size)

    def __call__(self, x: Array) -> tuple[Array, Array]:
        x, trend_vals = self.decomp(x)
        return x, trend_vals


class FourierLayer(eqx.Module):
    d_model: int = eqx.field(static=True)
    low_freq: int = eqx.field(static=True)
    factor: int = eqx.field(static=True)

    def __init__(self, d_model: int, low_freq: int = 1, factor: int = 1):
        self.d_model = d_model
        self.low_freq = low_freq
        self.factor = factor

    def topk(self, x_freq: Array) -> tuple[Array, tuple[Array, Array]]:
        l = x_freq.shape[0]
        topk = int(self.factor * math.log(l))
        _, idx = jnp.top_k(jnp.abs(x_freq), topk, axis=0, mode="largest", sorted=True)

        col_idx = jnp.arange(x_freq.shape[1])[None, :]

        x_freq = x_freq[idx, col_idx]

        return x_freq, (idx, col_idx)

    def extrapolate(self, x_freq: Array, f: Array, t: int) -> Array:
        x_freq = jnp.concatenate([x_freq, x_freq.conj()], axis=0)
        f = jnp.concatenate([f, -f], axis=0)
        t_a = rearrange(jnp.arange(t, dtype=jnp.float32), "t -> () t ()")

        amp = rearrange(jnp.abs(x_freq), "f d -> f () d")
        phase = rearrange(jnp.angle(x_freq), "f d -> f () d")

        x_time = amp * jnp.cos(2 * jnp.pi * f * t_a + phase)

        return reduce(x_time, "f t d -> t d", "sum")

    def __call__(self, x: Array) -> Array:
        t, d = x.shape
        x_freq = jnp.fft.rfft(x, axis=0)

        if t % 2 == 0:
            x_freq = x_freq[self.low_freq : -1]
            f = jnp.fft.rfftfreq(t)[self.low_freq : -1]
        else:
            x_freq = x_freq[self.low_freq :]
            f = jnp.fft.rfftfreq(t)[self.low_freq :]

        x_freq, idx = self.topk(x_freq)

        f = repeat(f, "f -> f d", d=x_freq.shape[1])
        f = rearrange(f[idx], "f d -> f () d")

        return self.extrapolate(x_freq, f, t)


class SeasonBlock(eqx.Module):
    season: nn.Conv1d
    poly_space: Array = eqx.field(static=True)

    def __init__(
        self, in_dim: int, out_dim: int, factor: int = 1, *, key: PRNGKeyArray
    ):
        season_poly = factor * min(32, int(out_dim // 2))

        self.season = nn.Conv1d(
            in_channels=in_dim,
            out_channels=season_poly,
            kernel_size=1,
            padding=0,
            key=key,
        )

        fourier_space = jnp.arange(0, out_dim, 1) / out_dim

        p1, p2 = (
            (season_poly // 2, season_poly // 2)
            if season_poly % 2 == 0
            else (season_poly // 2, season_poly // 2 + 1)
        )

        s1 = jnp.stack(
            [jnp.cos(2 * jnp.pi * p * fourier_space) for p in range(1, p1 + 1)], axis=0
        )
        s2 = jnp.stack(
            [jnp.sin(2 * jnp.pi * p * fourier_space) for p in range(1, p2 + 1)], axis=0
        )

        self.poly_space = jax.lax.stop_gradient(jnp.concat([s1, s2]))

    def __call__(self, input: Array):
        x = self.season(input)
        season_val = jnp.matmul(jnp.transpose(x, (0, 1)), self.poly_space)

        return jnp.transpose(season_val, (0, 1))


class FullAttention(eqx.Module):
    key: nn.Linear
    query: nn.Linear
    value: nn.Linear
    attn_drop: nn.Dropout
    resid_drop: nn.Dropout
    proj: nn.Linear
    n_head: int = eqx.field(static=True)
    inference: bool

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        *,
        key: PRNGKeyArray,
    ):
        self.inference = False
        keys = jax.random.split(key, 4)
        self.key = nn.Linear(n_embd, n_embd, key=keys[0])
        self.query = nn.Linear(n_embd, n_embd, key=keys[1])
        self.value = nn.Linear(n_embd, n_embd, key=keys[2])

        self.attn_drop = nn.Dropout(attn_p)
        self.resid_drop = nn.Dropout(resid_p)

        self.proj = nn.Linear(n_embd, n_embd, key=keys[3])

        self.n_head = n_head

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> tuple[Array, Array]:
        k1, k2 = jax.random.split(key)
        T, C = x.shape

        k = jnp.transpose(
            jnp.reshape(
                jax.vmap(self.key)(x), shape=(T, self.n_head, C // self.n_head)
            ),
            (1, 0, 2),
        )
        q = jnp.transpose(
            jnp.reshape(
                jax.vmap(self.query)(x), shape=(T, self.n_head, C // self.n_head)
            ),
            (1, 0, 2),
        )
        v = jnp.transpose(
            jnp.reshape(
                jax.vmap(self.value)(x), shape=(T, self.n_head, C // self.n_head)
            ),
            (1, 0, 2),
        )

        att = q @ jnp.transpose(k, (0, 2, 1)) * (1.0 / jnp.sqrt(k.shape[-1]))

        att = jax.nn.softmax(att, axis=-1)

        att = self.attn_drop(att, key=k1, inference=self.inference)

        y = att @ v

        y = jnp.reshape(jnp.transpose(y, (1, 0, 2)), (T, C))
        att = att.mean(0, keepdims=False)

        y = self.resid_drop(jax.vmap(self.proj)(y), key=k2, inference=self.inference)

        return y, att


class CrossAttention(eqx.Module):
    key: nn.Linear
    query: nn.Linear
    value: nn.Linear
    attn_drop: nn.Dropout
    resid_drop: nn.Dropout
    proj: nn.Linear
    n_head: int = eqx.field(static=True)
    inference: bool

    def __init__(
        self,
        n_embd: int,
        condition_embd: int,
        n_head: int,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        *,
        key: PRNGKeyArray,
    ):
        self.inference = False
        keys = jax.random.split(key, 4)
        self.key = nn.Linear(condition_embd, n_embd, key=keys[0])
        self.query = nn.Linear(n_embd, n_embd, key=keys[1])
        self.value = nn.Linear(condition_embd, n_embd, key=keys[2])

        self.attn_drop = nn.Dropout(attn_p)
        self.resid_drop = nn.Dropout(resid_p)

        self.proj = nn.Linear(n_embd, n_embd, key=keys[3])

        self.n_head = n_head

    def __call__(
        self, x: Array, encoder_output: Array, *, key: PRNGKeyArray
    ) -> tuple[Array, Array]:
        k1, k2 = jax.random.split(key)

        T, C = x.shape
        T_E, _ = encoder_output.shape

        k = jnp.transpose(
            jnp.reshape(
                jax.vmap(self.key)(encoder_output),
                shape=(T_E, self.n_head, C // self.n_head),
            ),
            (1, 0, 2),
        )
        q = jnp.transpose(
            jnp.reshape(
                jax.vmap(self.query)(x), shape=(T, self.n_head, C // self.n_head)
            ),
            (1, 0, 2),
        )
        v = jnp.transpose(
            jnp.reshape(
                jax.vmap(self.value)(encoder_output),
                shape=(T_E, self.n_head, C // self.n_head),
            ),
            (1, 0, 2),
        )
        att = q @ jnp.transpose(k, (0, 2, 1)) * (1.0 / jnp.sqrt(k.shape[-1]))

        att = jax.nn.softmax(att, axis=-1)

        att = self.attn_drop(att, key=k1, inference=self.inference)

        y = att @ v

        y = jnp.reshape(jnp.transpose(y, (1, 0, 2)), (T, C))
        att = att.mean(0, keepdims=False)

        y = self.resid_drop(jax.vmap(self.proj)(y), key=k2, inference=self.inference)

        return y, att


class EncoderBlock(eqx.Module):
    attn: FullAttention
    ln1: AdaLayerNorm
    ln2: nn.LayerNorm
    fc1: nn.Linear
    fc2: nn.Linear
    drop: nn.Dropout

    def __init__(
        self,
        n_emb: int = 1024,
        n_head: int = 16,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        mlp_times: int = 4,
        *,
        key: PRNGKeyArray,
    ):
        keys = jax.random.split(key, 4)
        self.ln1 = AdaLayerNorm(n_emb, key=keys[0])

        self.ln2 = nn.LayerNorm(n_emb, use_weight=True, use_bias=True)

        self.attn = FullAttention(n_emb, n_head, attn_p, resid_p, key=keys[1])

        self.fc1 = nn.Linear(n_emb, mlp_times * n_emb, key=keys[2])
        self.fc2 = nn.Linear(mlp_times * n_emb, n_emb, key=keys[2])
        self.drop = nn.Dropout(resid_p)

    def __call__(
        self,
        x: Array,
        timestep: Array,
        label_emb: Array | None = None,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Array, Array]:
        k1, k2 = jax.random.split(key)
        x = self.ln1(x, timestep, label_emb)
        a, att = self.attn(x, key=k1)
        out = x + a

        x = jax.vmap(self.ln2)(out)
        x = jax.vmap(self.fc1)(x)
        x = jax.nn.gelu(x)
        x = jax.vmap(self.fc2)(x)
        x = self.drop(x, key=k2)

        return x + out, att


class Encoder(eqx.Module):
    blocks: PyTree[EncoderBlock]
    inference: bool

    def __init__(
        self,
        n_layers: int = 14,
        n_emb: int = 1024,
        n_head: int = 16,
        attn_p: float = 0.0,
        resid_p: float = 0.0,
        mlp_times: int = 4,
        *,
        key: PRNGKeyArray,
    ):
        keys = jax.random.split(key, n_layers)
        make_block = lambda k: EncoderBlock(
            n_emb, n_head, attn_p, resid_p, mlp_times, key=k
        )

        self.blocks = eqx.filter_vmap(make_block)(keys)
        self.inference = False

    def __call__(
        self, x: Array, t: Array, label_emb: Array | None = None, *, key: PRNGKeyArray
    ):
        params, static = eqx.partition(self.blocks, eqx.is_array)

        def f(carry, _params):
            _x, k, iter = carry
            block = eqx.combine(_params, static)
            return (
                block(_x, t, label_emb, key=k)[0],
                jax.random.fold_in(k, iter),
                iter + 1,
            ), None

        (out, _, _), _ = jax.lax.scan(
            f,
            (x, key, 0),
            params,
        )

        return out


class DecoderBlock(eqx.Module):
    ln1: AdaLayerNorm
    ln2: nn.LayerNorm
    ln3: AdaLayerNorm
    attn1: FullAttention
    attn2: CrossAttention
    trend: TrendBlock
    seasonal: FourierLayer
    fc1: nn.Linear
    fc2: nn.Linear
    drop: nn.Dropout
    proj: nn.Conv1d
    linear: nn.Linear

    inference: bool

    def __init__(
        self,
        n_channel: int,
        n_feat: int,
        n_embd: int = 1024,
        n_head: int = 16,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        mlp_hidden_times: int = 4,
        condition_dim: int = 1024,
        *,
        key: PRNGKeyArray,
    ):
        keys = jax.random.split(key, 9)
        self.inference = False
        self.ln1 = AdaLayerNorm(n_embd, key=keys[0])
        self.ln2 = nn.LayerNorm(n_embd, use_weight=True, use_bias=True)
        self.attn1 = FullAttention(n_embd, n_head, attn_p, resid_p, key=keys[1])

        self.attn2 = CrossAttention(
            n_embd, condition_dim, n_head, attn_p, resid_p, key=keys[2]
        )

        self.ln3 = AdaLayerNorm(n_embd, key=keys[3])

        self.trend = TrendBlock(
            n_channel, n_channel, n_embd, n_feat, act=jax.nn.gelu, key=keys[4]
        )

        self.seasonal = FourierLayer(d_model=n_embd)

        self.fc1 = nn.Linear(n_embd, mlp_hidden_times * n_embd, key=keys[5])
        self.fc2 = nn.Linear(mlp_hidden_times * n_embd, n_embd, key=keys[6])
        self.drop = nn.Dropout(resid_p)

        self.proj = nn.Conv1d(n_channel, n_channel * 2, 1, key=keys[7])
        self.linear = nn.Linear(n_embd, n_feat, key=keys[8])

    def __call__(
        self,
        x: Array,
        encoder_output: Array,
        timestep: Array,
        label_emb: Array | None = None,
        *,
        key: PRNGKeyArray,
    ):

        k1, k2, k3 = jax.random.split(key, 3)

        a = self.ln1(x, timestep, label_emb)

        a, _ = self.attn1(a, key=k1)

        x = x + a

        a = self.ln3(x, timestep)

        a, _ = self.attn2(a, encoder_output, key=k2)

        x = x + a

        x1, x2 = jnp.array_split(self.proj(x), 2, axis=0)

        trend = self.trend(x1)
        season = self.seasonal(x2)

        out = jax.vmap(self.ln2)(x)

        out = jax.vmap(self.fc1)(out)
        out = jax.nn.gelu(out)
        out = jax.vmap(self.fc2)(out)
        out = self.drop(out, key=k3)

        x = x + out

        m = jnp.mean(x, axis=0, keepdims=False)

        return x - m, self.linear(m), trend, season


class Decoder(eqx.Module):
    blocks: PyTree[EncoderBlock]
    inference: bool
    d_model: int = eqx.field(static=True)
    n_feat: int = eqx.field(static=True)
    n_layer: int = eqx.field(static=True)

    def __init__(
        self,
        n_channel: int,
        n_feat: int,
        n_embd: int = 1024,
        n_head: int = 16,
        n_layer: int = 10,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        mlp_times: int = 4,
        condition_dim: int = 512,
        *,
        key: PRNGKeyArray,
    ):
        self.inference = False
        self.d_model = n_embd
        self.n_feat = n_feat
        self.n_layer = n_layer

        keys = jax.random.split(key, n_layer)
        make_block = lambda k: DecoderBlock(
            n_channel,
            n_feat,
            n_embd,
            n_head,
            attn_p,
            resid_p,
            mlp_times,
            condition_dim,
            key=k,
        )

        self.blocks = eqx.filter_vmap(make_block)(keys)

    def __call__(
        self,
        x: Array,
        t: Array,
        enc: Array,
        label_emb: Array | None = None,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Array, Array, Array, Array]:

        c = x.shape[0]

        season = jnp.zeros((c, self.d_model), dtype=jnp.float32)
        trend = jnp.zeros((c, self.n_feat), dtype=jnp.float32)
        mean = jnp.zeros((self.n_layer, self.n_feat))

        params, static = eqx.partition(self.blocks, eqx.is_array)

        def f(carry, _params):
            _x, _trend, _season, _mean, k, iter = carry
            block = eqx.combine(_params, static)
            _x, res_mean, res_trend, res_season = block(_x, enc, t, label_emb, key=k)

            _mean = _mean.at[iter].set(res_mean)

            return (
                _x,
                _trend + res_trend,
                _season + res_season,
                mean,
                jax.random.fold_in(key, iter),
                iter + 1,
            ), None

        (x, trend, season, mean, _, _), _ = jax.lax.scan(
            f, (x, trend, season, mean, key, 0), params
        )
        return x, mean, trend, season


class Transformer(eqx.Module):
    emb: Conv_MLP
    inverse: Conv_MLP
    combine_s: nn.Conv1d
    combine_m: nn.Conv1d
    encoder: Encoder
    pos_enc: LearnablePosEncoding
    decoder: Decoder
    pos_dec: LearnablePosEncoding

    inference: bool

    def __init__(
        self,
        n_feat: int,
        n_channel: int,
        n_layer_enc: int = 5,
        n_layer_dec: int = 14,
        n_embd: int = 1024,
        n_heads: int = 16,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        mlp_times: int = 4,
        max_len: int = 2048,
        conv_params: list | None = None,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ):
        keys = jax.random.split(key, 8)

        self.emb = Conv_MLP(n_feat, n_embd, resid_p=resid_p, key=keys[0])
        self.inverse = Conv_MLP(n_embd, n_feat, resid_p=resid_p, key=keys[1])

        if conv_params is None or conv_params[0] is None:
            if n_feat < 32 and n_channel < 64:
                kernel_size, padding = 1, 0
            else:
                kernel_size, padding = 5, 2
        else:
            kernel_size, padding = conv_params[0], conv_params[1]

        self.combine_s = nn.Conv1d(
            n_embd,
            n_feat,
            kernel_size,
            stride=1,
            padding=padding,
            padding_mode="circular",
            use_bias=False,
            key=keys[2],
        )
        self.combine_m = nn.Conv1d(
            n_layer_dec,
            1,
            kernel_size=1,
            stride=1,
            padding=0,
            padding_mode="circular",
            use_bias=False,
            key=keys[3],
        )

        self.encoder = Encoder(
            n_layer_enc, n_embd, n_heads, attn_p, resid_p, mlp_times, key=keys[4]
        )
        self.pos_enc = LearnablePosEncoding(
            n_embd, dropout=resid_p, max_len=max_len, key=keys[5]
        )

        self.decoder = Decoder(
            n_channel=n_channel,
            n_feat=n_feat,
            n_embd=n_embd,
            n_head=n_heads,
            n_layer=n_layer_dec,
            attn_p=attn_p,
            resid_p=resid_p,
            mlp_times=mlp_times,
            condition_dim=n_embd,
            key=keys[6],
        )
        self.pos_dec = LearnablePosEncoding(
            n_embd, dropout=resid_p, max_len=max_len, key=keys[7]
        )
        self.inference = False

    def __call__(
        self,
        x: Array,
        t: Array,
        return_res: bool = False,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Array, Array] | tuple[Array, Array, Array]:
        keys = jax.random.split(key)
        emb = self.emb(x, key=keys[0])

        inp_enc = self.pos_enc(emb, key=keys[1])

        enc_cond = self.encoder(inp_enc, t, key=keys[2])

        inp_dec = self.pos_dec(emb, key=keys[3])

        output, mean, trend, season = self.decoder(inp_dec, t, enc_cond, key=keys[4])

        res = self.inverse(output, key=keys[5])

        res_m = jnp.mean(res, axis=0, keepdims=True)

        season_error = self.combine_s(season.T).T

        trend = self.combine_m(mean) + res_m + trend

        if return_res:
            return trend, season_error, res - res_m

        return trend, season_error + res - res_m


class DiffusionTS(eqx.Module):
    model: Transformer
    seq_len: int = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    alphas_cumprod: Array = eqx.field(static=True)
    alphas_cumprod_minus_1_sqrt: Array = eqx.field(static=True)
    timesteps: int = eqx.field(static=True)
    posterior_var: Array = eqx.field(static=True)
    loss_weight: Array = eqx.field(static=True)
    posterior_mean_coef1: Array = eqx.field(static=True)
    inference: bool
    # sqrt_r_alphas_cumprod: Array = eqx.field(static=True)
    # sqrt_r1_alphas_cumprod: Array = eqx.field(static=True)
    posterior_mean_coef2: Array = eqx.field(static=True)

    def __init__(
        self,
        seq_len: int,
        feat_size: int,
        n_layer_enc: int = 3,
        n_layer_dec: int = 6,
        timesteps: int = 1000,
        d_model: int = 1024,
        n_heads: int = 4,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        mlp_times: int = 4,
        conv_params: list | None = None,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ):
        self.seq_len = feat_size
        self.in_channels = seq_len
        self.model = Transformer(
            n_feat=feat_size,
            n_channel=seq_len,
            n_layer_enc=n_layer_enc,
            n_layer_dec=n_layer_dec,
            n_embd=d_model,
            n_heads=n_heads,
            attn_p=attn_p,
            resid_p=resid_p,
            mlp_times=mlp_times,
            max_len=seq_len,
            conv_params=conv_params,
            key=key,
            **kwargs,
        )

        betas = cosine_beta(timesteps)

        alphas = 1.0 - betas
        self.alphas_cumprod = jnp.cumprod(alphas, axis=0)
        self.alphas_cumprod_minus_1_sqrt = jnp.sqrt(1.0 - self.alphas_cumprod)

        cumprod_prev = jnp.pad(self.alphas_cumprod[:-1], (1, 0), constant_values=1.0)

        self.posterior_var = betas * (1 - cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef1 = (
            betas * jnp.sqrt(cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - cumprod_prev) * jnp.sqrt(alphas) / (1.0 - self.alphas_cumprod)
        )

        self.timesteps = timesteps
        self.loss_weight = (
            jnp.sqrt(alphas) * jnp.sqrt(1.0 - self.alphas_cumprod) / betas / 100
        )
        self.inference = False

    def extract(self, a: Array, t: Array, shape):
        n = t.shape[0]
        out = jnp.take_along_axis(a, t, axis=-1)
        return jnp.reshape(out, (n, *((1,) * (len(shape) - 1))))

    def q_sample(self, key: PRNGKeyArray, x: Array) -> tuple[Array, Array]:
        n = x.shape[0]
        k1, k2 = jax.random.split(key)
        t = jax.random.randint(k1, (n,), 0, self.timesteps)
        noise = jax.random.normal(k2, x.shape)
        return (
            self.extract(self.alphas_cumprod, t, x.shape) * x
            + self.extract(self.alphas_cumprod_minus_1_sqrt, t, x.shape) * noise
        ), t  # .astype(jnp.float32)

    def noise(self, key: PRNGKeyArray, n: int):
        return jax.random.normal(key, (n, self.in_channels, self.seq_len))

    @eqx.filter_jit
    def generate(self, x: Array, key: PRNGKeyArray, t: Array):

        def f(carry, t):
            x, key, iter = carry
            key = jax.random.fold_in(key, iter)

            trend, season = self.model(x, t, key=key)

            # pred_noise = (self.extract(self.sqrt_r_alphas_cumprod, t, x.shape) * x - x_start) / self.extract(self.sqrt_r1_alphas_cumprod, t, x.shape)
            x_start = jnp.clip(trend + season, -1.0, 1.0)

            posterior_mean = (
                self.extract(self.posterior_mean_coef1, t, x.shape) * x_start
                + self.extract(self.posterior_mean_coef2, t, x.shape) * x
            )
            # posterior_var = self.model.extract(self.model.posterior_var, t, x.shape)
            clip_var = self.extract(
                jnp.log(jnp.clip(self.posterior_var, min=1e-20)), t, x.shape
            )

            noise = jax.lax.cond(
                jnp.all(t == 0),
                lambda k: jnp.zeros_like(x),
                lambda k: jax.random.normal(k, x.shape, dtype=jnp.float32),
                key,
            )

            pred = posterior_mean + jnp.exp(0.5 * clip_var) * noise

            return (pred, key, iter + 1), None

        (pred, _, _), _ = jax.lax.scan(f, (x, key, 0), t)

        return pred

    def __call__(
        self,
        x: Array,
        t: Array | None = None,
        return_res: bool = False,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Array, Array] | tuple[Array, Array, Array] | Array:
        if not self.inference and t is not None:
            return self.model(x, t, return_res, key=key)
        else:
            ts = jnp.expand_dims(jnp.arange(self.timesteps - 1, -1, step=-1), 1)
            x = self.generate(x, key, ts)
            return x


def cosine_beta(timesteps: int, s: float = 0.008) -> Array:
    steps = timesteps + 1
    x = jnp.linspace(0, timesteps, steps, dtype=jnp.float32)
    alphas_cumprod = jnp.cos(((x / timesteps) + s) / (1 + s) * jnp.pi * 0.5) ** 2
    alphas_cumprod /= alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return jnp.clip(betas, 0, 0.999)
