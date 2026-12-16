import jax
from jax.tree_util import GetAttrKey, register_pytree_with_keys_class


def auto_pytree_with_keys(children: tuple[str, ...], aux_data: tuple[str, ...]):
    def decorator(cls):
        def tree_flatten_with_keys(obj):
            children_ = [(GetAttrKey(chld), getattr(obj, chld)) for chld in children]
            aux_data_ = tuple(getattr(obj, aux) for aux in aux_data)
            return children_, aux_data_

        def tree_unflatten(aux_data_, children_):
            obj = object.__new__(cls)
            for f, value in zip(children, children_, strict=True):
                setattr(obj, f, value)
            for f, value in zip(aux_data, aux_data_, strict=True):
                setattr(obj, f, value)
            return obj

        cls.tree_flatten_with_keys = tree_flatten_with_keys
        cls.tree_unflatten = tree_unflatten
        if "__call__" in cls.__dict__:
            cls.__call__ = jax.named_call(cls.__call__, name=cls.__name__)

        return register_pytree_with_keys_class(cls)

    return decorator
