import jax
import jax.numpy as jnp


@jax.named_call
def global_norm(grad):
    return jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in jax.tree.leaves(grad)))


@jax.named_call
def clip_grads(grad, max_grad, eps=1e-6, norm=None):
    """
    Clip gradient using global norm.
    Pass `norm` to avoid recomputing it if you track the gradients
    """
    if norm is None:
        norm = global_norm(grad)
    scale = jnp.where(norm <= max_grad, 1.0, max_grad / (norm + eps))
    return jax.tree.map(lambda g: g * scale, grad)
