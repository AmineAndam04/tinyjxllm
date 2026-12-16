import jax
import jax.numpy as jnp
from einops import rearrange
from jaxtyping import Array, PRNGKeyArray

from tinyjxllm.layers.base import auto_pytree_with_keys
from tinyjxllm.layers.embedding import RoPE
from tinyjxllm.layers.linear import Linear


@auto_pytree_with_keys(
    children=("w_query", "w_key", "w_value", "w_output", "rope"),
    aux_data=("d_model", "num_heads", "num_kv_heads", "use_bias"),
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

    def __call__(self, x: Array, token_positions: Array | None = None) -> Array:
        with jax.named_scope("query"):
            query = rearrange(self.w_query(x), "... seq (h d) -> ... seq h d ", h=self.num_heads)
        with jax.named_scope("key"):
            key = rearrange(self.w_key(x), "... seq (g d) -> ... seq g d ", g=self.num_kv_heads)
        with jax.named_scope("value"):
            value = rearrange(self.w_value(x), "... seq (g d) -> ... seq g d ", g=self.num_kv_heads)
        if self.rope:
            if token_positions is None:
                token_positions = jnp.arange(x.shape[-2])
            token_positions = token_positions[..., :, None]
            query = self.rope(query, token_positions)
            key = self.rope(key, token_positions)
        with jax.named_scope("attention"):
            out = jax.nn.dot_product_attention(
                query=query, key=key, value=value, is_causal=True
            )  # ,implementation="cudnn")
        with jax.named_scope("out"):
            out = rearrange(out, "... seq h d -> ... seq (h d)")
            return self.w_output(out)
