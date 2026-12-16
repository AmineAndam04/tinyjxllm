import jax
from jaxtyping import Array, PRNGKeyArray

from tinyjxllm.layers.attention import SelfAttention
from tinyjxllm.layers.base import auto_pytree_with_keys
from tinyjxllm.layers.embedding import Embedding, RoPE
from tinyjxllm.layers.linear import FeedForward, Linear
from tinyjxllm.layers.normalize import RMSNorm


@auto_pytree_with_keys(
    children=("norm1", "attn", "norm2", "ff"),
    aux_data=(),
)
class TransformerBlock:
    """
    Transformer block = pre-norm + multi-head attention + pre-norm + feedforward
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        d_ff: int | None = None,
        *,
        use_bias: bool = False,
        act_fun: str = "silu",
        eps: float = 1e-5,
        rope: RoPE | None = None,
        key: PRNGKeyArray,
    ) -> None:
        key1, key2 = jax.random.split(key)
        self.norm1 = RMSNorm(d_model=d_model, eps=eps)
        self.attn = SelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            use_bias=use_bias,
            rope=rope,
            key=key1,
        )

        self.norm2 = RMSNorm(d_model=d_model, eps=eps)
        self.ff = FeedForward(d_model=d_model, d_ff=d_ff, act_fun=act_fun, key=key2)

    def __call__(self, x: Array, token_positions: None | Array = None) -> Array:
        x = x + self.attn(x=self.norm1(x), token_positions=token_positions)
        x = x + self.ff(self.norm2(x))
        return x


@auto_pytree_with_keys(
    children=("token_embeddings", "blocks", "ln_final", "lm_head"),
    aux_data=("context_length",),
)
class TransformerLM:
    """
    Transformer Language model with RoPE embeddings
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        d_ff: int | None = None,
        *,
        rope_theta: float = 10000.0,
        use_bias: bool = False,
        act_fun: str = "silu",
        tie_embeddings: bool = False,
        eps: float = 1e-5,
        key: PRNGKeyArray,
    ) -> None:
        assert d_model % num_heads == 0
        keys = jax.random.split(key, num_layers + 2)
        self.context_length = context_length

        rope = RoPE(theta=rope_theta, d_h=d_model // num_heads, max_seq_len=context_length)
        self.token_embeddings = Embedding(vocab_size, d_model, key=keys[0])
        self.blocks = tuple(
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                d_ff=d_ff,
                use_bias=use_bias,
                act_fun=act_fun,
                eps=eps,
                rope=rope,
                key=keys[i + 1],
            )
            for i in range(num_layers)
        )
        self.ln_final = RMSNorm(d_model=d_model, eps=eps)
        if not tie_embeddings:
            self.lm_head = Linear(d_model, vocab_size, use_bias=False, key=keys[-1])
        else:
            self.lm_head = None

    def __call__(self, token_ids: Array, token_positions: Array | None = None) -> Array:
        x = self.token_embeddings(token_ids)
        for block in self.blocks:
            x = block(x, token_positions)
        x = self.ln_final(x)
        with jax.named_scope("lm_head"):
            if self.lm_head is None:
                return self.token_embeddings.decode(x)
            return self.lm_head(x)
