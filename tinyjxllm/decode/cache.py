from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class KV_cache:
    k_cache: Array  # (batch,seq,g,d)
    v_cache: Array  # (batch,seq,g,d)
    seq_pos: Array  # (batch,)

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


def kv_cache_init(model_config, num_prompts, dtype=jnp.float32):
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
