from functools import partial

import jax
import jax.numpy as jnp
from einops import rearrange
from jaxtyping import Array, PRNGKeyArray

from tinyjxllm.decode.cache import Linear_KV_cache
from tinyjxllm.layers.base import auto_pytree_with_keys
from tinyjxllm.layers.embedding import RoPE
from tinyjxllm.layers.linear import Linear
from tinyjxllm.layers.normalize import l2_normalize
from tinyjxllm.layers.utils import get_padding_mask


def delta_linear_attention_sequential(
    query: Array,
    key: Array,
    value: Array,
    beta: Array,
    uwk_accum: Linear_KV_cache | None = None,
):
    input_dtype = query.dtype
    if input_dtype == jnp.bfloat16:
        precision = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
    elif input_dtype == jnp.float16:
        precision = jax.lax.DotAlgorithmPreset.F16_F16_F32
    else:
        precision = None
    assert query.shape == key.shape == value.shape
    B, H, S, D = query.shape
    kv_accum = (
        jnp.zeros((B, H, D, D), dtype=input_dtype) if uwk_accum is None else uwk_accum.kv_accum
    )
    xs = (query, key, value, beta)
    xs = jax.tree.map(lambda x: jnp.moveaxis(x, -2, 0), xs)

    def linear_attn_step(carry, x):
        qt, kt, vt, bt = x
        kv_accum = carry
        delta = bt * (
            vt
            - jnp.einsum(
                "... a b, ... b -> ... a",
                kv_accum,
                kt,
                precision=precision,
                preferred_element_type=jnp.float32,
            ).astype(input_dtype)
        )
        kv_accum = kv_accum + jnp.einsum(
            "... a, ... b-> ... a b",
            delta,
            kt,
            precision=precision,
            preferred_element_type=jnp.float32,
        ).astype(input_dtype)
        ot = jnp.einsum("... a b, ... b -> ... a", kv_accum, qt)
        return kv_accum, ot.astype(input_dtype)

    kv_accum, out = jax.lax.scan(linear_attn_step, kv_accum, xs)
    out = jnp.moveaxis(out, 0, -2)
    if uwk_accum is None:
        return out
    else:
        return out, Linear_KV_cache(kv_accum=kv_accum, k_accum=None, seq_pos=uwk_accum.seq_pos + S)


def delta_linear_attention_chunkwise(
    query: Array,
    key: Array,
    value: Array,
    beta: Array,
    num_chunks: int,
    *,
    seq_lengths: Array | None = None,
    uwk_accum: Linear_KV_cache | None = None,
    return_hidden_state: bool = False,
):
    input_dtype = query.dtype
    if input_dtype == jnp.bfloat16:
        precision = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
    elif input_dtype == jnp.float16:
        precision = jax.lax.DotAlgorithmPreset.F16_F16_F32
    else:
        precision = None
    B, H, S, D = query.shape
    assert S % num_chunks == 0
    if seq_lengths is not None:
        mask = get_padding_mask(S=S, seq_lengths=seq_lengths).swapaxes(-1, -2)
        beta = jnp.where(mask, beta, 0.0).astype(input_dtype)
        query = jnp.where(mask, query, 0.0).astype(input_dtype)
    query, key, value = jax.tree.map(
        lambda x: x.reshape(B, H, num_chunks, S // num_chunks, D), (query, key, value)
    )
    beta = beta.reshape(B, H, num_chunks, S // num_chunks, 1)
    # Compute T
    bkk = beta * jnp.einsum(
        " ... a b, ... c b -> ... a c",
        key,
        key,
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    rhs = beta.astype(jnp.float32) * jnp.eye(S // num_chunks, dtype=jnp.float32)
    T = jax.lax.linalg.triangular_solve(
        bkk, rhs, left_side=True, lower=True, unit_diagonal=True
    ).astype(input_dtype)
    W = jnp.einsum(
        " ... a b, ... b c -> ... a c",
        T,
        key,
        precision=precision,
        preferred_element_type=jnp.float32,
    ).astype(input_dtype)
    U = jnp.einsum(
        " ... a b, ... b c -> ... a c",
        T,
        value,
        precision=precision,
        preferred_element_type=jnp.float32,
    ).astype(input_dtype)

    # Compute hidden states
    def hidden_state_step(carry, x):
        kt, ut, wt = x
        uws = ut - jnp.einsum("... a b, ... c b -> ... a c", wt, carry)
        new_carry = carry + jnp.einsum("... a b, ... a c -> ... b c", uws, kt)
        return new_carry, (carry, uws)

    init = jnp.zeros((B, H, D, D), dtype=input_dtype)
    xs = jax.tree.map(lambda x: jnp.moveaxis(x, -3, 0), (key, U, W))
    last_hidden_state, (hidden_states, uws) = jax.lax.scan(hidden_state_step, init, xs)
    hidden_states = jnp.moveaxis(hidden_states, 0, -3)
    uws = jnp.moveaxis(uws, 0, -3)
    # compute the output
    qk = jnp.einsum(
        "... a b, ... c b -> ... a c",
        query,
        key,
        precision=precision,
        preferred_element_type=jnp.float32,
    ).astype(input_dtype)
    qk = jnp.tril(qk)
    qkuws = jnp.einsum(" ... a b, ... b c -> ... a c", qk, uws)
    qs = jnp.einsum("... a b, ... c b -> ... a c", query, hidden_states)
    out = qs + qkuws
    out = out.reshape(B, H, S, D)
    if return_hidden_state:
        return out, Linear_KV_cache(
            kv_accum=last_hidden_state,
            k_accum=None,
            seq_pos=uwk_accum.seq_pos + (S if seq_lengths is None else seq_lengths),
        )
    return out


@auto_pytree_with_keys(
    children=("w_query", "w_key", "w_value", "w_output", "beta", "rope"),
    aux_data=(
        "d_model",
        "num_heads",
        "use_bias",
        "feature_map",
        "qk_normalize",
        "sum_normalize",
        "mode",
        "linear_attn",
        "linear_attn_prefill",
        "linear_attn_decode",
        "eps",
    ),
)
class DeltaLinearAttention:
    """
    Delta linear Attention layer
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        use_bias: bool = False,
        rope: RoPE | None = None,
        *,
        feature_map: None | str = None,
        qk_normalize: bool = True,
        sum_normalize: bool = False,
        mode: str = "chunkwise",
        num_chunks: int = 4,
        eps: float = 1e-6,
        key: PRNGKeyArray,
    ) -> None:
        assert d_model % num_heads == 0
        assert mode in ["sequential", "chunkwise"]
        if rope is not None:
            assert rope.d_h == d_model // num_heads
        if feature_map:
            assert feature_map in RIGESTRY_FEATURE_MAP
        self.d_model = d_model
        self.num_heads = num_heads
        self.use_bias = use_bias
        self.rope = rope
        self.feature_map = (
            jax.nn.identity if feature_map is None else RIGESTRY_FEATURE_MAP[feature_map]
        )
        self.qk_normalize = qk_normalize
        self.sum_normalize = sum_normalize
        self.eps = eps
        key1, key2, key3, key4, key5 = jax.random.split(key, 5)

        self.w_query = Linear(
            in_features=d_model, out_features=d_model, use_bias=use_bias, key=key1
        )
        self.w_key = Linear(in_features=d_model, out_features=d_model, use_bias=use_bias, key=key2)
        self.w_value = Linear(
            in_features=d_model, out_features=d_model, use_bias=use_bias, key=key3
        )
        self.w_output = Linear(
            in_features=d_model, out_features=d_model, use_bias=use_bias, key=key4
        )
        self.beta = Linear(in_features=d_model, out_features=num_heads, use_bias=use_bias, key=key5)
        self.mode = mode
        match mode:
            case "sequential":
                self.linear_attn = partial(delta_linear_attention_sequential)
            case "chunkwise":
                self.linear_attn = partial(delta_linear_attention_chunkwise, num_chunks=num_chunks)
        # in case we prefill
        self.linear_attn_prefill = partial(delta_linear_attention_chunkwise, num_chunks=num_chunks)
        # in case we decode
        self.linear_attn_decode = partial(
            delta_linear_attention_sequential,
        )

    def __call__(
        self,
        x: Array,
        token_positions: Array | None = None,
        kv_cache: None | Linear_KV_cache = None,
        prefill: bool = False,
        seq_lengths: Array | None = None,
    ):
        with jax.named_scope("query"):
            query = rearrange(self.w_query(x), "... seq (h d) -> ... h seq d ", h=self.num_heads)
        with jax.named_scope("key"):
            key = rearrange(self.w_key(x), "... seq (h d) -> ... h seq d ", h=self.num_heads)
        with jax.named_scope("value"):
            value = rearrange(self.w_value(x), "... seq (h d) -> ... h seq d ", h=self.num_heads)
        with jax.named_scope("beta"):
            beta = rearrange(self.beta(x), "... seq h -> ... h seq", h=self.num_heads)
            beta = jax.nn.sigmoid(beta)[..., None]

        # Feature map
        query = self.feature_map(query)
        key = self.feature_map(key)
        # QK norm
        if self.qk_normalize:
            query = l2_normalize(query, eps=self.eps)
            key = l2_normalize(key, eps=self.eps)
        # Sum normalization, Eq in the "Linear Transformers Are Secretly Fast Weight Programmers" paper
        if self.sum_normalize:
            query = query / jnp.maximum(jnp.sum(query, axis=-1, keepdims=True), self.eps)
            key = key / jnp.maximum(jnp.sum(key, axis=-1, keepdims=True), self.eps)
        if self.rope:
            if token_positions is None:
                token_positions = jnp.arange(x.shape[-2])
                if kv_cache is not None:
                    token_positions = kv_cache.seq_pos[:, None] + token_positions
            token_positions = token_positions[..., None, :]
            query = self.rope(query, token_positions)
            key = self.rope(key, token_positions)

        with jax.named_scope("delta_attention"):
            if kv_cache is not None:
                if prefill:
                    out, kv_cache = self.linear_attn_prefill(
                        query=query,
                        key=key,
                        value=value,
                        beta=beta,
                        uwk_accum=kv_cache,
                        seq_lengths=seq_lengths,
                        return_hidden_state=True,
                    )
                else:
                    out, kv_cache = self.linear_attn_decode(
                        query=query, key=key, value=value, beta=beta, uwk_accum=kv_cache
                    )
            else:
                out = self.linear_attn(query=query, key=key, beta=beta, value=value)

        with jax.named_scope("out"):
            out = rearrange(out, "... h seq d -> ... seq (h d)")
            out = self.w_output(out)
        if kv_cache is not None:
            return out, kv_cache
        return out


def elu_(x):
    return jax.nn.elu(x) + 1


RIGESTRY_FEATURE_MAP = {
    "relu": jax.nn.relu,
    "elu": elu_,
}
