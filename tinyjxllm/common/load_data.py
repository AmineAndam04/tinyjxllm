from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


@jax.profiler.annotate_function
def data_loading(data: Any, batch_size: int, context_length: int, rng):
    """
    Lazy loading of data
    """
    starts = rng.integers(0, len(data) - context_length, size=batch_size)
    idx = starts[:, None] + np.arange(context_length + 1)
    window = np.asarray(data[idx], dtype=np.int32)
    return jnp.asarray(window[:, :-1]), jnp.asarray(window[:, 1:])


def iterate_eval_data(data, batch_size: int, context_length: int):
    """
    Iterate over the entire validation
    """
    starts = np.arange(0, len(data) - context_length, context_length)
    for i in range(0, len(starts), batch_size):
        with jax.profiler.TraceAnnotation("eval_load"):
            idx = starts[i : i + batch_size, None] + np.arange(context_length + 1)
            window = np.asarray(data[idx], dtype=np.int32)
            x, y = jnp.asarray(window[:, :-1]), jnp.asarray(window[:, 1:])
        yield x, y


def load_list_of_text(data_path):
    with open(data_path, "r", encoding="utf-8") as file:
        txt = file.read().splitlines()
    return txt
