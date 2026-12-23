import jax
import jax.numpy as jnp
from einops import rearrange
from jaxtyping import Array, PRNGKeyArray

from tinyjxllm.decode.cache import KV_cache
from tinyjxllm.layers.base import auto_pytree_with_keys
from tinyjxllm.layers.embedding import RoPE
from tinyjxllm.layers.linear import Linear


@auto_pytree_with_keys(
    children=("w_query", "w_key", "w_value", "w_output", "rope"),
    aux_data=("d_model", "num_heads", "num_kv_heads", "use_bias", "local_window_size"),
)
class SelfAttention:
    """
    Self Attention layer (MHA, GQA, MQA)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        local_window_size: int | None = None,
        use_bias: bool = False,
        rope: RoPE | None = None,
        *,
        key: PRNGKeyArray,
    ) -> None:
        assert d_model % num_heads == 0
        assert num_heads % num_kv_heads == 0
        if rope is not None:
            assert rope.d_h == d_model // num_heads
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.local_window_size = local_window_size
        self.use_bias = use_bias
        self.rope = rope
        d_h = d_model // num_heads
        key1, key2, key3, key4 = jax.random.split(key, 4)
        self.w_query = Linear(
            in_features=d_model, out_features=d_model, use_bias=use_bias, key=key1
        )
        self.w_key = Linear(
            in_features=d_model, out_features=num_kv_heads * d_h, use_bias=use_bias, key=key2
        )
        self.w_value = Linear(
            in_features=d_model, out_features=num_kv_heads * d_h, use_bias=use_bias, key=key3
        )
        self.w_output = Linear(
            in_features=d_model, out_features=d_model, use_bias=use_bias, key=key4
        )

    def __call__(
        self,
        x: Array,
        token_positions: Array | None = None,
        kv_cache: None | KV_cache = None,
        prefill: bool = False,
        seq_lengths: Array | None = None,
    ):
        with jax.named_scope("query"):
            query = rearrange(self.w_query(x), "... seq (h d) -> ... seq h d ", h=self.num_heads)
        with jax.named_scope("key"):
            key = rearrange(self.w_key(x), "... seq (g d) -> ... seq g d ", g=self.num_kv_heads)
        with jax.named_scope("value"):
            value = rearrange(self.w_value(x), "... seq (g d) -> ... seq g d ", g=self.num_kv_heads)

        if self.rope:
            if token_positions is None:
                token_positions = jnp.arange(x.shape[-2])
                if kv_cache is not None:
                    token_positions = kv_cache.seq_pos[:, None] + token_positions
            token_positions = token_positions[..., :, None]
            query = self.rope(query, token_positions)
            key = self.rope(key, token_positions)

        with jax.named_scope("kv_cache"):
            if kv_cache is not None:
                kv_cache = kv_cache.update(key, value, seq_lengths)

        with jax.named_scope("attention"):
            if kv_cache is None or prefill:
                out = jax.nn.dot_product_attention(
                    query=query,
                    key=key,
                    value=value,
                    is_causal=True,
                    local_window_size=self.local_window_size,
                    query_seq_lengths=seq_lengths,
                    key_value_seq_lengths=seq_lengths,
                    # implementation="cudnn",
                )
            else:
                assert x.shape[-2] == 1
                out = jax.nn.dot_product_attention(
                    query=query,
                    key=kv_cache.k_cache,
                    value=kv_cache.v_cache,
                    key_value_seq_lengths=kv_cache.cache_pos,  # we pre-allocate kv-cache, so we don't want to attend to empty positions
                    # ,implementation="cudnn"
                )

        with jax.named_scope("out"):
            out = rearrange(out, "... seq h d -> ... seq (h d)")
            out = self.w_output(out)
        if kv_cache is not None:
            return out, kv_cache
        return out
