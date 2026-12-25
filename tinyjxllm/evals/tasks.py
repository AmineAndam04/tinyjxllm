import jax
import numpy as np
from datasets import load_dataset

from tinyjxllm.evals.preprocess import process_hellaswag, process_multi_choice, process_wikitext


def get_wikitext_data(tokenizer, return_dataset=False, context_length: int | None = None):
    dataset = load_dataset(
        path="EleutherAI/wikitext_document_level",
        name="wikitext-2-raw-v1",
        split="validation",
    )

    def process(row):
        tokens = process_wikitext(row)
        tokens = tokenizer.encode(tokens)
        return {"tokens": tokens}

    dataset = dataset.map(process)
    if return_dataset:
        return dataset
    else:
        dataset = dataset.with_format("numpy", columns=["tokens"])
        rows = dataset["tokens"]
        lengths = np.array([len(row) for row in rows], dtype=np.int32)
        tokens = np.zeros((len(rows), lengths.max()), dtype=np.int32)
        for i, row in enumerate(rows):
            tokens[i, : len(row)] = row
        mask = np.arange(tokens.shape[1])[None, :] < lengths[:, None]
        tokens, mask = jax.device_put((tokens, mask))
        return {"tokens": tokens, "mask": mask}


def get_hellaswag_data(tokenizer, return_dataset=False, context_length: int | None = None):

    dataset = load_dataset("Rowan/hellaswag", split="validation")

    def process(row):
        question = process_hellaswag(
            row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize()
        )
        choices = list(map(process_hellaswag, row["endings"]))
        return {
            "question": tokenizer.encode(question),
            "choices": [tokenizer.encode(" " + choice) for choice in choices],
            "label": int(row["label"]),
        }

    dataset = dataset.map(process)
    if return_dataset:
        return dataset
    else:
        assert context_length is not None
        return process_multi_choice(dataset, context_length, num_choices=4)


def get_piqa_data(tokenizer, return_dataset=False, context_length: int | None = None):
    dataset = load_dataset("baber/piqa", split="validation")

    def process(row):
        question = tokenizer.encode(row["goal"])
        choices = list(map(tokenizer.encode, [" " + row["sol1"], " " + row["sol2"]]))
        return {
            "question": question,
            "choices": choices,
            "label": int(row["label"]),
        }

    dataset = dataset.map(process)
    if return_dataset:
        return dataset
    else:
        assert context_length is not None
        return process_multi_choice(dataset, context_length, num_choices=2)


def get_arc_easy_data(tokenizer, return_dataset=False, context_length: int | None = None):
    dataset = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation")

    def process(row):
        question = tokenizer.encode("Question: " + row["question"] + "\nAnswer:")
        choices = [tokenizer.encode(" " + choice) for choice in row["choices"]["text"]]
        label = row["choices"]["label"].index(row["answerKey"])
        return {
            "question": question,
            "choices": choices,
            "label": label,
        }

    dataset = dataset.filter(lambda row: len(row["choices"]["text"]) == 4)
    dataset = dataset.map(process)
    if return_dataset:
        return dataset
    else:
        assert context_length is not None
        return process_multi_choice(dataset, context_length, num_choices=4)


def get_winogrande_data(tokenizer, return_dataset=False, context_length: int | None = None):
    dataset = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")

    def process(row):
        prefix, suffix = row["sentence"].split("_", 1)
        question = tokenizer.encode(prefix.rstrip())
        suffix = " " + suffix.strip()
        choices = [
            tokenizer.encode(" " + row["option1"] + suffix),
            tokenizer.encode(" " + row["option2"] + suffix),
        ]
        suffix = tokenizer.encode(" " + suffix.strip())
        return {
            "question": question,
            "choices": choices,
            "target_length": len(suffix),
            "label": int(row["answer"]) - 1,
        }

    dataset = dataset.map(process)
    if return_dataset:
        return dataset
    else:
        assert context_length is not None
        return process_multi_choice(dataset, context_length, num_choices=2)


def get_lambada_data(tokenizer, return_dataset=False, context_length: int | None = None):
    dataset = load_dataset("EleutherAI/lambada_openai", "default", split="test")

    def process(row):
        context, completion = row["text"].rsplit(" ", 1)
        completion = " " + completion
        context, completion = list(map(tokenizer.encode, [context, completion]))
        return {"context": context, "completion": completion}

    dataset = dataset.map(process)
    if return_dataset:
        return dataset
    else:
        assert context_length is not None
        rows = np.zeros((dataset.shape[0], context_length), dtype=np.int32)
        mask = np.zeros((dataset.shape[0], context_length), dtype=np.int32)

        for i, row in enumerate(dataset):
            context = row["context"]
            completion = row["completion"]
            assert 0 < len(completion) < context_length
            text = (context + completion)[-context_length:]
            n = len(text)
            k = len(completion)
            rows[i, :n] = text
            mask[i, n - k - 1 : n - 1] = 1
        return {"tokens": rows, "mask": mask}
