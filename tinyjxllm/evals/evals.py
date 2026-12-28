from functools import partial

from tinyjxllm.common.loss import (
    compute_accuracy,
    compute_last_accuracy_ppl,
    compute_strided_perplexity,
)
from tinyjxllm.evals.tasks import (
    get_arc_easy_data,
    get_hellaswag_data,
    get_lambada_data,
    get_piqa_data,
    get_wikitext_data,
    get_winogrande_data,
)


def eval_full_pp(model, data, args):
    x = data["tokens"]
    mask = data["mask"]
    return compute_strided_perplexity(
        model, x, mask, args.context_length, args.batch_size, args.stride
    )


def eval_multi_choices(model, data, args, num_choices):
    return compute_accuracy(
        model, data["tokens"], data["mask"], data["label"], args.batch_size, num_choices
    )


def eval_last_element(model, data, args):
    return compute_last_accuracy_ppl(model, data["tokens"], data["mask"], args.batch_size)


def evaluate_tasks(model, datasets, args):
    results = {}
    for task, data in datasets.items():
        _, eval_fn = TASKS_REGISTRY[task]
        results[task] = eval_fn(model, data, args)
    return results


def prepare_tasks(tokenizer, args):
    datasets = {}
    for task in args.eval_tasks:
        get_data, _ = TASKS_REGISTRY[task]
        datasets[task] = get_data(tokenizer, context_length=args.context_length)
    return datasets


TASKS_REGISTRY = {
    "wikitext": (get_wikitext_data, eval_full_pp),
    "hellaswag": (get_hellaswag_data, partial(eval_multi_choices, num_choices=4)),
    "piqa": (get_piqa_data, partial(eval_multi_choices, num_choices=2)),
    "arc_easy": (get_arc_easy_data, partial(eval_multi_choices, num_choices=4)),
    "winogrande": (get_winogrande_data, partial(eval_multi_choices, num_choices=2)),
    "lambada": (get_lambada_data, eval_last_element),
}
