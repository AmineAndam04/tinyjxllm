from functools import cache

import jax
import jax.numpy as jnp
from einops import rearrange
from jaxtyping import Array, ArrayLike, Int, PRNGKeyArray

from tinyjxllm.layers.base import auto_pytree_with_keys
from tinyjxllm.layers.init import initialize


@auto_pytree_with_keys(
    children=("embeddings",),
    aux_data=("num_embeddings", "dim_embedding"),
)
class Embedding:
    """
    Embedding layer
    """

    def __init__(self, num_embeddings: int, dim_embedding: int, *, key: PRNGKeyArray) -> None:
        self.num_embeddings = num_embeddings
        self.dim_embedding = dim_embedding
        # self.embeddings = normal_init(key, (num_embeddings, dim_embedding), std=0.02)
        self.embeddings = initialize(
            init_name="normal", key=key, shape=(num_embeddings, dim_embedding), init_param=0.02
        )

    def __call__(self, x: Int[ArrayLike, ...]) -> Array:
        if not jnp.issubdtype(x.dtype, jnp.integer):
            raise TypeError(f"Inputs should be integers, got {x.dtype}")
        return self.embeddings.at[x].get(mode="fill", fill_value=jnp.nan)

    def decode(self, x: Array):
        return x @ self.embeddings.T


@cache
def rope_rotations(max_seq_len: int, d_h: int, theta: float):
    """
    A function to cache the "cos" and "sin" values of RoPE embeddings
    """
    with jax.ensure_compile_time_eval():
        exponents = -jnp.arange(0, d_h, step=2) / d_h
        thetas = theta**exponents
        position = jnp.arange(max_seq_len)
        rotates = jnp.outer(position, thetas)
        rotates = jnp.repeat(rotates, 2, axis=-1)
        return jnp.cos(rotates), jnp.sin(rotates)  # of shape (max_seq_len,d_h)


@auto_pytree_with_keys(
    children=(),
    aux_data=("theta", "d_h", "max_seq_len"),
)
class RoPE:
    """
    Rotary Position Embeddings
    """

    def __init__(self, theta: float, d_h: int, max_seq_len: int) -> None:
        self.theta = theta
        self.d_h = d_h
        self.max_seq_len = max_seq_len

    def __call__(self, x: Array, token_positions: Array) -> Array:
        """
        token_position is assumed of (seq,) shape
        """
        x_dtype = x.dtype
        x = x.astype(jnp.float32)

        coses, sines = rope_rotations(max_seq_len=self.max_seq_len, d_h=self.d_h, theta=self.theta)
        coses = coses[token_positions]
        sines = sines[token_positions]
        frst, scnd = jnp.unstack(rearrange(x, " ... (i j) -> ... i j", j=2), axis=-1)
        x_sins = rearrange(jnp.stack([-scnd, frst], axis=-1), "... i j -> ... (i j)")
        return (x * coses + x_sins * sines).astype(x_dtype)
