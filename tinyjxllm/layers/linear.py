import math

import jax
from jaxtyping import Array, PRNGKeyArray

from tinyjxllm.layers.base import auto_pytree_with_keys
from tinyjxllm.layers.init import initialize
from tinyjxllm.layers.utils import find_d_ff_

ACT_FUN = {"silu": jax.nn.silu, "relu": jax.nn.relu}

# TODO: check the uniform, and constant
# TODO: check other initializers


@auto_pytree_with_keys(
    children=("weight", "bias"),
    aux_data=("in_features", "out_features", "use_bias"),
)
class Linear:
    """
    Linear layer
    """

    def __init__(
        self, in_features: int, out_features: int, use_bias: bool = True, *, key: PRNGKeyArray
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = use_bias
        wkey, bkey = jax.random.split(key)
        lim = 1 / math.sqrt(in_features)
        # self.weight = uniform_init(wkey, (out_features, in_features), lim)
        self.weight = initialize(
            init_name="symmetric_uniform",
            key=wkey,
            shape=(out_features, in_features),
            init_param=lim,
        )
        # self.bias = constant_init(shape=(out_features,), constant=0) if use_bias else None
        self.bias = (
            initialize(init_name="constant", key=bkey, shape=(out_features,), init_param=0)
            if use_bias
            else None
        )

    def __call__(self, x: Array) -> Array:
        # jnp.einsum("...k,jk->...j",x,self.weight)
        x = x @ self.weight.T
        if self.use_bias:
            x = x + self.bias
        return x


@auto_pytree_with_keys(
    children=("w1", "w2", "w3"),
    aux_data=("d_model", "d_ff", "act_fun"),
)
class FeedForward:
    """
    The position-wise feedforward layer of a Transformer
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        act_fun: str = "silu",
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.d_model = d_model
        self.act_fun = ACT_FUN[act_fun]
        if d_ff is None:
            d_ff = find_d_ff_(d_model=d_model)
        self.d_ff = d_ff
        key1, key2, key3 = jax.random.split(key, 3)
        self.w1 = Linear(in_features=d_model, out_features=d_ff, use_bias=False, key=key1)
        self.w2 = Linear(in_features=d_ff, out_features=d_model, use_bias=False, key=key2)
        self.w3 = Linear(in_features=d_model, out_features=d_ff, use_bias=False, key=key3)

    def __call__(self, x: Array) -> Array:
        return self.w2(self.act_fun(self.w1(x)) * self.w3(x))
