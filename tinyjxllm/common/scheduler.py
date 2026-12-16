import math

import jax


# Cosine annealing
@jax.profiler.annotate_function
def cosine_annealing(t, lr_max, lr_min, t_warmup, t_final):
    if t < t_warmup:
        return (t / t_warmup) * lr_max

    if t >= t_final:
        return lr_min

    return lr_min + 0.5 * (1 + math.cos(math.pi * (t - t_warmup) / (t_final - t_warmup))) * (
        lr_max - lr_min
    )
