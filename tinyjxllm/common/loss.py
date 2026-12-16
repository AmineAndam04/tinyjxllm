import jax
import jax.numpy as jnp
from jaxtyping import Array


def cross_entropy_loss(logits: Array, targets: Array) -> Array:
    """
    Cross entropy loss
    """
    logits = logits.astype(jnp.float32)
    logsumexp = jax.nn.logsumexp(logits, axis=-1)
    z = jnp.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    return (logsumexp - z).mean()


def perplexity(logits: Array, targets: Array) -> Array:
    """
    Perplexity
    """
    return jnp.exp(cross_entropy_loss(logits, targets))
