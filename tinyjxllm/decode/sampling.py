import jax
import jax.numpy as jnp


def greedy_sampling(logits, **kwargs):
    return jnp.argmax(logits, axis=-1)


def random_sampling(logits, key, temp, **kwargs):
    return jax.random.categorical(key, logits / temp, axis=-1)


def top_k_sampling(logits, key, top_k, temp, **kwargs):
    k_logits, k_indices = jax.lax.top_k(logits, top_k)
    choice = random_sampling(k_logits, key, temp)
    return jnp.take_along_axis(k_indices, choice[..., None], axis=-1)[..., 0]


def top_p_sampling(logits, key, top_p, temp, **kwargs):
    logits = logits / temp
    sorted_idx = jnp.argsort(-logits)
    sorted_logits = jnp.take_along_axis(logits, sorted_idx, axis=-1)
    probs = jax.nn.softmax(sorted_logits)
    cum_probs = jnp.cumsum(probs, axis=-1)
    keep = (cum_probs - probs) < top_p
    masked = jnp.where(keep, sorted_logits, -jnp.inf)
    choice = jax.random.categorical(key, masked)
    return jnp.take_along_axis(sorted_idx, choice[..., None], axis=-1)[..., 0]


RIGESTRY_SAMPLING = {
    "greedy": greedy_sampling,
    "random": random_sampling,
    "top_k": top_k_sampling,
    "top_p": top_p_sampling,
}
