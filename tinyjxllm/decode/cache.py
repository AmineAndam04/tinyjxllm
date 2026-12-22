from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array


# KV cache for MHA
@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class KV_cache:
    k_cache: Array  # (batch,seq,g,d)
    v_cache: Array  # (batch,seq,g,d)
    seq_pos: Array  # (batch,) used for ring caching and also for RoPE

    @property
    def cache_pos(self):
        return jnp.minimum(self.seq_pos, self.k_cache.shape[1])

    def update(self, k, v, seq_lengths=None):
        batch_size, seq_len = k.shape[:2]
        context_length = self.k_cache.shape[1]
        batch_idx = jnp.arange(batch_size)[:, None]
        seq_idx = (jnp.arange(seq_len) + self.seq_pos[:, None]) % context_length
        return KV_cache(
            k_cache=self.k_cache.at[batch_idx, seq_idx].set(k),
            v_cache=self.v_cache.at[batch_idx, seq_idx].set(v),
            seq_pos=self.seq_pos + (seq_len if seq_lengths is None else seq_lengths),
        )


def mha_kv_cache_init(model_config, num_prompts, dtype=jnp.float32):
    num_kv_heads = model_config.num_kv_heads if model_config.use_gqa else model_config.num_heads
    shape = (num_prompts, model_config.context_length, num_kv_heads, int(model_config.d_key))
    return tuple(
        KV_cache(
            k_cache=jnp.zeros(shape, dtype=dtype),
            v_cache=jnp.zeros(shape, dtype=dtype),
            seq_pos=jnp.zeros((num_prompts,), dtype=jnp.int32),
        )
        for _ in range(model_config.num_layers)
    )


# Caching for Linear attention
@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Linear_KV_cache:
    kv_accum: Array
    k_accum: Array | None
    seq_pos: Array


def linear_kv_cache_init(model_config, num_prompts, dtype=jnp.float32):
    kv_accum_shape = (num_prompts, model_config.num_heads, model_config.d_key, model_config.d_key)
    k_accum = (num_prompts, model_config.num_heads, model_config.d_key)
    if model_config.attn_type == "delta":
        k_accum = None
    else:
        k_accum = None if not model_config.use_denominator else jnp.zeros(k_accum, dtype=dtype)
    return tuple(
        Linear_KV_cache(
            kv_accum=jnp.zeros(kv_accum_shape, dtype=dtype),
            k_accum=k_accum,
            seq_pos=jnp.zeros((num_prompts,), dtype=jnp.int32),
        )
        for _ in range(model_config.num_layers)
    )


# Gated delta
@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Gated_Delta_KV_cache:
    kv_accum: Array
    seq_pos: Array
    q_conv_cache: Array
    k_conv_cache: Array
    v_conv_cache: Array


def gated_delta_kv_cache_init(model_config, num_prompts, dtype=jnp.float32):
    D = model_config.d_key
    kv_accum_shape = (num_prompts, model_config.num_heads, D, D)
    conv_cache_shape = (num_prompts, model_config.kernel_size - 1, model_config.d_model)
    return tuple(
        Gated_Delta_KV_cache(
            kv_accum=jnp.zeros(kv_accum_shape, dtype=jnp.float32),
            seq_pos=jnp.zeros((num_prompts,), dtype=jnp.int32),
            q_conv_cache=jnp.zeros(conv_cache_shape, dtype=dtype),
            k_conv_cache=jnp.zeros(conv_cache_shape, dtype=dtype),
            v_conv_cache=jnp.zeros(conv_cache_shape, dtype=dtype),
        )
        for _ in range(model_config.num_layers)
    )


RIGISTRY_CACHES = {
    "mha": mha_kv_cache_init,
    "linear": linear_kv_cache_init,
    "delta": linear_kv_cache_init,
    "gated_delta": gated_delta_kv_cache_init,
}


def kv_cache_init(model_config, num_prompts, dtype=jnp.float32):
    return RIGISTRY_CACHES[model_config.attn_type](model_config, num_prompts, dtype)
