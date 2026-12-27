import jax
import jax.numpy as jnp
from jaxtyping import Array

from tinyjxllm.layers.base import auto_pytree_with_keys


@auto_pytree_with_keys(
    children=("gain",),
    aux_data=("d_model", "eps"),
)
class RMSNorm:
    """
    Root Mean Square normalization
    """

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        self.d_model = d_model
        self.eps = eps
        self.gain = jnp.ones((d_model,))

    def __call__(self, x: Array) -> Array:
        x_dtype = x.dtype
        x = x.astype(jnp.float32)
        ms = jnp.mean(x**2, axis=-1, keepdims=True)
        x = x * jax.lax.rsqrt(ms + self.eps) * self.gain.astype(jnp.float32)
        return x.astype(x_dtype)


@jax.named_call
def l2_normalize(x, eps):
    x_dtype = x.dtype
    x = x.astype(jnp.float32)
    ms = jnp.sum(x**2, axis=-1, keepdims=True)
    x = x * jax.lax.rsqrt(ms + eps)
    return x.astype(x_dtype)
