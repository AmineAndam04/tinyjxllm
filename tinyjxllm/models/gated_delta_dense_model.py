from functools import partial

import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from tinyjxllm.decode.cache import Gated_Delta_KV_cache
from tinyjxllm.layers.base import auto_pytree_with_keys
from tinyjxllm.layers.embedding import Embedding, RoPE
from tinyjxllm.layers.gated_delta_attn import GatedDeltaLinearAttention
from tinyjxllm.layers.linear import FeedForward, Linear
from tinyjxllm.layers.normalize import RMSNorm


@auto_pytree_with_keys(
    children=("norm1", "attn", "norm2", "ff"),
    aux_data=(),
)
class GatedDeltaAttentionBlock:
    """
    Delta linear block = pre-norm + delta linear attention + pre-norm + feedforward
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int | None = None,
        *,
        feature_map: None | str = None,
        kernel_size: int = 4,
        qk_normalize: bool = True,
        sum_normalize: bool = False,
        mode: str = "chunkwise",
        num_chunks: int = 4,
        use_bias: bool = False,
        act_fun: str = "silu",
        eps: float = 1e-5,
        rope: RoPE | None = None,
        key: PRNGKeyArray,
    ) -> None:
        key1, key2 = jax.random.split(key)
        self.norm1 = RMSNorm(d_model=d_model, eps=eps)
        self.attn = GatedDeltaLinearAttention(
            d_model=d_model,
            num_heads=num_heads,
            use_bias=use_bias,
            rope=rope,
            feature_map=feature_map,
            kernel_size=kernel_size,
            qk_normalize=qk_normalize,
            sum_normalize=sum_normalize,
            mode=mode,
            num_chunks=num_chunks,
            eps=eps,
            key=key1,
        )

        self.norm2 = RMSNorm(d_model=d_model, eps=eps)
        self.ff = FeedForward(d_model=d_model, d_ff=d_ff, act_fun=act_fun, key=key2)

    def __call__(
        self,
        x: Array,
        token_positions: Array | None = None,
        kv_cache: Gated_Delta_KV_cache | None = None,
        prefill: bool = False,
        seq_lengths: Array | None = None,
    ):
        attn_out = self.attn(
            x=self.norm1(x),
            token_positions=token_positions,
            kv_cache=kv_cache,
            prefill=prefill,
            seq_lengths=seq_lengths,
        )
        if kv_cache is not None:
            attn_out, kv_cache = attn_out
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        if kv_cache is not None:
            return x, kv_cache
        return x


@auto_pytree_with_keys(
    children=("token_embeddings", "blocks", "ln_final", "lm_head"),
    aux_data=("context_length",),
)
class GatedDeltaLinearTransformerLM:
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
        d_ff: int | None = None,
        *,
        feature_map: None | str = None,
        kernel_size: int = 4,
        qk_normalize: bool = True,
        sum_normalize: bool = False,
        mode: str = "chunkwise",
        num_chunks: int = 4,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
        rope_max_seq_len: int | None = None,
        use_bias: bool = False,
        act_fun: str = "silu",
        tie_embeddings: bool = False,
        eps: float = 1e-5,
        key: PRNGKeyArray,
    ) -> None:
        assert d_model % num_heads == 0
        keys = jax.random.split(key, num_layers + 2)
        self.context_length = context_length
        rope_max_seq_len = context_length if rope_max_seq_len is None else rope_max_seq_len
        rope = None
        if use_rope:
            rope = RoPE(theta=rope_theta, d_h=d_model // num_heads, max_seq_len=rope_max_seq_len)
        self.token_embeddings = Embedding(vocab_size, d_model, key=keys[0])
        self.blocks = tuple(
            GatedDeltaAttentionBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                feature_map=feature_map,
                kernel_size=kernel_size,
                qk_normalize=qk_normalize,
                sum_normalize=sum_normalize,
                mode=mode,
                num_chunks=num_chunks,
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

    @partial(
        jax.jit,
        static_argnames=("prefill",),
        donate_argnames=("kv_cache",),
    )
    def __call__(
        self,
        token_ids: Array,
        token_positions: Array | None = None,
        kv_cache: None | tuple = None,
        prefill: bool = False,
        seq_lengths: Array | None = None,
    ):
        x = self.token_embeddings(token_ids)
        updated_kv_cache = []
        for i, block in enumerate(self.blocks):
            if kv_cache is None:
                x = block(x, token_positions=token_positions)
            else:
                x, block_kv_cache = block(
                    x,
                    token_positions=token_positions,
                    kv_cache=kv_cache[i],
                    prefill=prefill,
                    seq_lengths=seq_lengths,
                )
                updated_kv_cache.append(block_kv_cache)
        if kv_cache is not None:
            if prefill and seq_lengths is not None:
                x = x[jnp.arange(x.shape[0]), seq_lengths - 1]
            else:
                x = x[:, -1, :]
        x = self.ln_final(x)
        with jax.named_scope("lm_head"):
            logits = self.token_embeddings.decode(x) if self.lm_head is None else self.lm_head(x)
            if kv_cache is None:
                return logits
            else:
                return logits, tuple(updated_kv_cache)
