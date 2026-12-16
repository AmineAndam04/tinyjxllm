import jax
import jax.nn.initializers as jax_init
from jaxtyping import PRNGKeyArray


def symmetric_uniform(key: PRNGKeyArray, shape: tuple, lim: float):
    return jax.random.uniform(key=key, shape=shape, minval=-lim, maxval=lim)


def initialize(
    init_name: str, key: PRNGKeyArray, shape: tuple, init_param: float, lower=-2.0, upper=2.0
):
    if init_name == "symmetric_uniform":
        return symmetric_uniform(key, shape, init_param)

    initializer = getattr(jax_init, init_name)
    if init_name in ["constant", "delta_orthogonal", "uniform", "normal", "orthogonal"]:
        initializer = initializer(init_param)
    elif init_name == "truncated_normal":
        initializer = initializer(init_param, lower=lower, upper=upper)
    elif init_name == "variance_scaling":
        raise ValueError("Not implemented")
    else:
        initializer = initializer()
    return initializer(key, shape)
