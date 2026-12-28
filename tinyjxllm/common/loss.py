import jax
import jax.numpy as jnp
from jaxtyping import Array


def cross_entropy_loss(logits, targets, reduction="mean"):
    """
    Cross entropy loss
    """
    logits = logits.astype(jnp.float32)
    logsumexp = jax.nn.logsumexp(logits, axis=-1)
    z = jnp.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    if reduction == "none":
        return logsumexp - z
    elif reduction == "sum":
        return (logsumexp - z).sum()
    elif reduction == "mean":
        return (logsumexp - z).mean()


def perplexity(logits: Array, targets: Array) -> Array:
    """
    Perplexity
    """
    return jnp.exp(cross_entropy_loss(logits, targets))


def compute_strided_perplexity(model, x, mask, context_length, batch_size, stride=1):
    seq_length = x.shape[-1]
    loss = 0
    start_idx = 0
    end_idx = 0
    prev_end_idx = 0
    while end_idx < seq_length - 1:
        end_idx = min(start_idx + context_length, seq_length - 1)
        for i in range(0, x.shape[0], batch_size):
            X = x[i : i + batch_size, start_idx:end_idx]
            window_length = X.shape[-1]
            if window_length < context_length:
                X = jnp.pad(X, ((0, 0), (0, context_length - window_length)))

            logits = model(X)[:, prev_end_idx - start_idx : window_length, :]
            y = x[i : i + batch_size, prev_end_idx + 1 : end_idx + 1]
            target_mask = mask[i : i + batch_size, prev_end_idx + 1 : end_idx + 1]
            step_loss = cross_entropy_loss(logits, y, reduction="none")
            loss += jnp.where(target_mask, step_loss, 0.0).sum()

        start_idx += stride
        prev_end_idx = end_idx

    return {"ppl": jnp.exp(loss / mask[:, 1:].sum())}


def compute_accuracy(model, x, mask, label, batch_size, num_choices):
    x = jnp.asarray(x, dtype=jnp.int32)
    mask = jnp.asarray(mask, dtype=jnp.bool_)
    label = jnp.asarray(label)

    num_batches = x.shape[0] // batch_size
    last_idx = num_batches * batch_size

    def prob_step(carry, x_mask):
        X, mask_X = x_mask

        logits = model(X)[:, :-1, :]
        log_probs = -cross_entropy_loss(logits, X[:, 1:], reduction="none")

        log_probs = jnp.where(mask_X[:, :-1], log_probs, 0.0)
        scores = log_probs.sum(axis=-1)

        return carry, scores

    x_scan, mask_scan = jax.tree.map(
        lambda a: a[:last_idx].reshape((num_batches, batch_size, a.shape[-1])),
        (x, mask),
    )

    _, scores = jax.lax.scan(prob_step, None, (x_scan, mask_scan))
    scores = scores.reshape(-1)

    if last_idx < x.shape[0]:
        _, last_scores = prob_step(None, (x[last_idx:], mask[last_idx:]))
        scores = jnp.concatenate([scores, last_scores])

    lengths = mask[:, :-1].sum(axis=-1)
    scores_norm = (scores / lengths).reshape((-1, num_choices))
    scores = scores.reshape((-1, num_choices))

    return {
        "acc": (jnp.argmax(scores, axis=-1) == label).mean(),
        "acc_norm": (jnp.argmax(scores_norm, axis=-1) == label).mean(),
    }


def compute_last_accuracy_ppl(model, x, mask, batch_size):
    x = jnp.asarray(x, dtype=jnp.int32)
    mask = jnp.asarray(mask, dtype=jnp.bool_)
    num_batches = x.shape[0] // batch_size
    last_idx = num_batches * batch_size

    def prob_step(carry, x_mask):
        X, mask_X = x_mask
        logits = model(X)[:, :-1, :]
        log_probs = -cross_entropy_loss(logits, X[:, 1:], reduction="none")
        log_probs = jnp.where(mask_X[:, :-1], log_probs, 0.0)
        scores = log_probs.sum(axis=-1)
        pred = jnp.argmax(logits, axis=-1)
        correct = jnp.where(mask_X[:, :-1], pred == X[:, 1:], True).all(axis=-1)
        return carry, (scores, correct)

    x_scan, mask_scan = jax.tree.map(
        lambda a: a[:last_idx].reshape((num_batches, batch_size, a.shape[-1])), (x, mask)
    )
    _, (scores, correct) = jax.lax.scan(prob_step, None, (x_scan, mask_scan))
    scores = scores.reshape(-1)
    correct = correct.reshape(-1)
    if last_idx < x.shape[0]:
        _, (last_scores, last_correct) = prob_step(None, (x[last_idx:], mask[last_idx:]))
        scores = jnp.concatenate([scores, last_scores])
        correct = jnp.concatenate([correct, last_correct])
    return {"acc": correct.mean(), "ppl": jnp.exp(-scores.mean())}
