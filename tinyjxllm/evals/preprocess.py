import re

import numpy as np


# From: https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/wikitext/preprocess_wikitext.py
def process_wikitext(doc):
    string = doc["page"]
    # contractions
    string = string.replace("s '", "s'")
    string = re.sub(r"/' [0-9]/", r"/'[0-9]/", string)
    # number separators
    string = string.replace(" @-@ ", "-")
    string = string.replace(" @,@ ", ",")
    string = string.replace(" @.@ ", ".")
    # punctuation
    string = string.replace(" : ", ": ")
    string = string.replace(" ; ", "; ")
    string = string.replace(" . ", ". ")
    string = string.replace(" ! ", "! ")
    string = string.replace(" ? ", "? ")
    string = string.replace(" , ", ", ")
    # double brackets
    string = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", string)
    string = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", string)
    string = re.sub(r"{\s*([^}]*?)\s*}", r"{\1}", string)
    string = re.sub(r"\"\s*([^\"]*?)\s*\"", r'"\1"', string)
    string = re.sub(r"'\s*([^']*?)\s*'", r"'\1'", string)
    # miscellaneous
    string = string.replace("= = = =", "====")
    string = string.replace("= = =", "===")
    string = string.replace("= =", "==")
    string = string.replace(" " + chr(176) + " ", chr(176))
    string = string.replace(" \n", "\n")
    string = string.replace("\n ", "\n")
    string = string.replace(" N ", " 1 ")
    string = string.replace(" 's", "'s")

    return string


# From https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/hellaswag/utils.py
def process_hellaswag(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def process_multi_choice(dataset, context_length, num_choices):
    """
    it support the case where we add the choices at the end of the question
    """
    rows = np.zeros((num_choices * dataset.shape[0], context_length), dtype=np.int32)
    mask = np.zeros((num_choices * dataset.shape[0], context_length), dtype=np.int32)
    i = 0
    for row in dataset:
        question = row["question"]
        choices = row["choices"]
        for j, choice in enumerate(choices):
            assert len(choice) < context_length
            text = (question + choice)[-context_length:]
            n = len(text)
            k = row.get("target_length", len(choice))
            rows[i + j, :n] = text
            mask[i + j, n - k - 1 : n - 1] = 1

        i += num_choices
    return {"tokens": rows, "mask": mask, "label": np.array(dataset["label"])}
