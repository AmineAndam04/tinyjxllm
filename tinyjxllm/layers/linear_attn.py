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
from tinyjxllm.layers.utils import get_causal_mask, get_padding_mask


def linear_attention_sequential(
    query: Array,
    key: Array,
    value: Array,
    kvk_accum: Linear_KV_cache | None = None,
    use_denominator: bool = False,
    eps: float = 1e-6,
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
    if kvk_accum is None:
        kv_accum = jnp.zeros((B, H, D, D), dtype=input_dtype)
        k_accum = None if not use_denominator else jnp.zeros((B, H, D), dtype=input_dtype)
    else:
        kv_accum, k_accum = kvk_accum.kv_accum, kvk_accum.k_accum
    hidden_state = (kv_accum, k_accum)
    xs = (query, key, value)
    xs = jax.tree.map(lambda x: jnp.moveaxis(x, -2, 0), xs)

    def linear_attn_step(carry, x):
        qt, kt, vt = x
        kv_accum, k_accum = carry
        kv_accum = kv_accum + jnp.einsum(
            "... a, ... b-> ... a b",
            kt,
            vt,
            precision=precision,
            preferred_element_type=jnp.float32,
        ).astype(input_dtype)
        k_accum = (
            None
            if not use_denominator
            else (k_accum.astype(jnp.float32) + kt.astype(jnp.float32)).astype(input_dtype)
        )
        ot = jnp.einsum(
            "... a, ... a b -> ... b",
            qt,
            kv_accum,
            precision=precision,
            preferred_element_type=jnp.float32,
        )
        if use_denominator:
            denominator = eps + jnp.einsum(
                "... a, ... a -> ...",
                qt.astype,
                k_accum,
                precision=precision,
                preferred_element_type=jnp.float32,
            )
            ot = ot / (denominator + eps)[..., None]
        return (kv_accum, k_accum), ot.astype(input_dtype)

    hidden_state, out = jax.lax.scan(linear_attn_step, hidden_state, xs)
    out = jnp.moveaxis(out, 0, -2)
    if kvk_accum is None:
        return out
    else:
        return out, Linear_KV_cache(
            kv_accum=hidden_state[0], k_accum=hidden_state[1], seq_pos=kvk_accum.seq_pos + S
        )


def linear_attention_chunkwise(
    query: Array,
    key: Array,
    value: Array,
    num_chunks: int,
    *,
    is_causal: bool = False,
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
    if is_causal:
        mask = jnp.tril(jnp.ones((S // num_chunks, S // num_chunks), dtype=bool))
    query = query.reshape(B, H, num_chunks, S // num_chunks, D)
    key = key.reshape(B, H, num_chunks, S // num_chunks, D)
    value = value.reshape(B, H, num_chunks, S // num_chunks, D)
    # Compute hidden states
    kv = jnp.einsum(
        " ... a b, ... a c -> ... b c",
        key,
        value,
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    hidden_states = jax.lax.associative_scan(jnp.add, kv, axis=-3)
    hidden_states = jnp.concatenate(
        [jnp.zeros_like(hidden_states[..., :1, :, :]), hidden_states[..., :-1, :, :]], axis=-3
    ).astype(input_dtype)
    # Compute the output
    qk = jnp.einsum(
        "... a b, ... c b -> ... a c",
        query,
        key,
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    if is_causal:
        qk = jnp.where(mask, qk, 0.0)
    qk = qk.astype(input_dtype)
    intra = jnp.einsum("... a b, ... b c -> ... a c", qk, value)
    inter = jnp.einsum(" ... a b, ... b c -> ... a c", query, hidden_states)
    return (intra + inter).reshape(B, H, S, D)


def linear_attention_parallel(
    query: Array,
    key: Array,
    value: Array,
    *,
    is_causal: bool = False,
    seq_lengths: Array | None = None,
    use_denominator: bool = False,
    eps: float = 1e-6,
    kvk_accum: Linear_KV_cache | None = None,
    return_hidden_state: bool = False,
):
    """
    Implements a fully parallel Linear Attention.
    The shapes are of shape (batch, num_heads,sequence_length,d_model).
    Inspired from "_dot_product_attention_core", an internal JAX function
    """
    input_dtype = query.dtype
    if input_dtype == jnp.bfloat16:
        precision = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
    elif input_dtype == jnp.float16:
        precision = jax.lax.DotAlgorithmPreset.F16_F16_F32
    else:
        precision = None
    assert query.shape == key.shape == value.shape
    S = query.shape[-2]
    mask = None
    if is_causal:
        causal_mask = get_causal_mask(S)
        mask = causal_mask if mask is None else mask & causal_mask
    if seq_lengths is not None:
        seq_mask = get_padding_mask(S=S, seq_lengths=seq_lengths)
        mask = seq_mask if mask is None else mask & seq_mask
    qk = jnp.einsum(
        "... a b, ... c b -> ... a c",
        query,
        key,
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    if mask is not None:
        qk = jnp.where(mask, qk, 0.0)
    if use_denominator:
        qk = qk / (qk.sum(axis=-1, keepdims=True) + eps)
    qk = qk.astype(input_dtype)
    out = jnp.einsum("... a b, ... b c -> ... a c", qk, value)
    if return_hidden_state:
        if seq_lengths is not None:
            key_mask = get_padding_mask(S=S, seq_lengths=seq_lengths).swapaxes(-1, -2)
            key = jnp.where(key_mask, key, 0)
        kv_accum = jnp.einsum(
            " ... a b, ... a c -> ... b c",
            key,
            value,
            precision=precision,
            preferred_element_type=jnp.float32,
        )
        k_accum = jnp.sum(key.astype(jnp.float32), axis=-2) if use_denominator else None
        return out, Linear_KV_cache(
            kv_accum=kv_accum,
            k_accum=k_accum,
            seq_pos=kvk_accum.seq_pos + (key.shape[-2] if seq_lengths is None else seq_lengths),
        )
    return out


@auto_pytree_with_keys(
    children=("w_query", "w_key", "w_value", "w_output", "rope"),
    aux_data=(
        "d_model",
        "num_heads",
        "use_bias",
        "feature_map",
        "qk_normalize",
        "mode",
        "linear_attn",
        "linear_attn_prefill",
        "linear_attn_decode",
        "eps",
    ),
)
class LinearAttention:
    """
    Linear Attention layer
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        use_bias: bool = False,
        rope: RoPE | None = None,
        *,
        feature_map: None | str = None,
        qk_normalize: bool = False,
        mode: str = "parallel",
        use_denominator: bool = False,
        num_chunks: int = 4,
        eps: float = 1e-6,
        key: PRNGKeyArray,
    ) -> None:
        assert d_model % num_heads == 0
        assert mode in ["parallel", "sequential", "chunkwise"]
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
        self.eps = eps
        key1, key2, key3, key4 = jax.random.split(key, 4)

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
        self.mode = mode
        match mode:
            case "parallel":
                self.linear_attn = partial(
                    linear_attention_parallel,
                    is_causal=True,
                    use_denominator=use_denominator,
                    eps=eps,
                )
            case "sequential":
                self.linear_attn = partial(
                    linear_attention_sequential, use_denominator=use_denominator, eps=eps
                )
            case "chunkwise":
                self.linear_attn = partial(
                    linear_attention_chunkwise, num_chunks=num_chunks, is_causal=True
                )
        # in case we prefill
        self.linear_attn_prefill = partial(
            linear_attention_parallel,
            is_causal=True,
            use_denominator=use_denominator,
            eps=eps,
        )
        # in case we decode
        self.linear_attn_decode = partial(
            linear_attention_sequential,
            use_denominator=use_denominator,
            eps=eps,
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
        # Feature map
        query = self.feature_map(query)
        key = self.feature_map(key)

        # QK norm
        if self.qk_normalize:
            query = l2_normalize(query, eps=self.eps)
            key = l2_normalize(key, eps=self.eps)
        if self.rope:
            if token_positions is None:
                token_positions = jnp.arange(x.shape[-2])
                if kv_cache is not None:
                    token_positions = kv_cache.seq_pos[:, None] + token_positions
            token_positions = token_positions[..., None, :]
            query = self.rope(query, token_positions)
            key = self.rope(key, token_positions)

        with jax.named_scope("attention"):
            if kv_cache is not None:
                if prefill:
                    out, kv_cache = self.linear_attn_prefill(
                        query=query,
                        key=key,
                        value=value,
                        kvk_accum=kv_cache,
                        seq_lengths=seq_lengths,
                        return_hidden_state=True,
                    )
                else:
                    out, kv_cache = self.linear_attn_decode(
                        query=query, key=key, value=value, kvk_accum=kv_cache
                    )
            else:
                out = self.linear_attn(query=query, key=key, value=value)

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
