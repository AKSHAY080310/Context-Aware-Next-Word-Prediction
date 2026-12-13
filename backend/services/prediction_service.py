"""Prediction logic for the custom word-level models and the GPT-2 family."""

from __future__ import annotations

import time

import numpy as np
from nltk.tokenize import word_tokenize

from backend.services.model_manager import (
    MODEL_CONFIG,
    model_manager
)

DEFAULT_TOP_K = 5
MAX_TOP_K = 10

# How many of the highest-probability candidates are inspected before
# punctuation / special tokens are filtered out. Much cheaper than
# sorting the whole vocabulary (84k entries for the LSTM).
CANDIDATE_POOL = 256

SPECIAL_TOKENS = ("<PAD>", "<UNK>")


def is_wordlike(token: str) -> bool:
    """True if the token contains at least one letter or digit.

    Filters out pure punctuation such as ",", "." and the PTB-style
    quote tokens (`` and '') that NLTK produces.
    """

    return any(char.isalnum() for char in token)


def lookup_token(token: str, word_to_id: dict, unk_id: int):
    """Return (id, known). Falls back to the lower-cased form because
    users often type capitals the vocabulary only has in lower case."""

    if token in word_to_id:
        return word_to_id[token], True

    lowered = token.lower()

    if lowered in word_to_id:
        return word_to_id[lowered], True

    return unk_id, False


def _as_probabilities(values: np.ndarray) -> np.ndarray:
    """Return a probability vector.

    The saved models end in a softmax. If a model ever returns raw
    logits instead, convert them rather than showing nonsense
    percentages.
    """

    values = np.asarray(values, dtype=np.float64)

    if values.min() >= 0.0 and abs(values.sum() - 1.0) < 1e-2:
        return values

    shifted = values - values.max()
    exp = np.exp(shifted)

    return exp / exp.sum()


def _top_candidates(probabilities: np.ndarray, pool: int) -> np.ndarray:
    pool = min(pool, probabilities.shape[0])

    indices = np.argpartition(probabilities, -pool)[-pool:]

    return indices[np.argsort(probabilities[indices])[::-1]]


def _custom_prediction(
    model_key: str,
    text: str,
    top_k: int,
    words_only: bool
):

    started = time.perf_counter()

    cfg = MODEL_CONFIG[model_key]
    context_size = cfg["context_size"]

    resources = model_manager.get(model_key)

    word_to_id = resources["word_to_id"]
    id_to_word = resources["id_to_word"]

    tokens = word_tokenize(text)

    if not tokens:
        raise ValueError("Please enter some text.")

    unk_id = word_to_id.get("<UNK>", 1)
    pad_id = word_to_id.get("<PAD>", 0)

    context = tokens[-context_size:]

    token_ids = []
    unknown_tokens = []

    for token in context:
        token_id, known = lookup_token(token, word_to_id, unk_id)
        token_ids.append(token_id)

        if not known:
            unknown_tokens.append(token)

    padded = context_size - len(token_ids)

    token_ids = [pad_id] * padded + token_ids

    batch = np.asarray([token_ids], dtype=np.int32)

    # Calling the model directly avoids the per-call overhead of
    # Keras predict(), which is noticeable for single-sample requests.
    output = resources["model"](batch, training=False)

    probabilities = _as_probabilities(np.asarray(output)[0])

    def collect(candidates):
        found = []

        for idx in candidates:

            word = id_to_word.get(int(idx), "<UNK>")

            if word in SPECIAL_TOKENS:
                continue

            if words_only and not is_wordlike(word):
                continue

            prob = float(probabilities[idx])

            found.append({
                "word": word,
                "probability": prob,
                "percentage": round(prob * 100, 2),
                "unit": "word",
            })

            if len(found) >= top_k:
                break

        return found

    predictions = collect(
        _top_candidates(probabilities, CANDIDATE_POOL)
    )

    if (
        len(predictions) < top_k
        and probabilities.shape[0] > CANDIDATE_POOL
    ):
        # Extremely punctuation-heavy distribution: fall back to a full sort.
        predictions = collect(np.argsort(probabilities)[::-1])

    return {
        "input_text": text,
        "tokens": tokens,
        "context_tokens": context,
        "unknown_tokens": unknown_tokens,
        "padded": padded,
        "predictions": predictions,
        "top_k_probability": round(
            sum(item["probability"] for item in predictions), 4
        ),
        "model": cfg["label"],
        "context_size": context_size,
        "prediction_unit": "word",
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def _huggingface_prediction(
    model_key: str,
    text: str,
    top_k: int,
    words_only: bool
):

    started = time.perf_counter()

    resources = model_manager.get(model_key)

    tokenizer = resources["tokenizer"]
    torch = resources["torch"]
    device = resources["device"]

    # A trailing space would become its own token and hurt the prediction.
    encoded = tokenizer(
        text.rstrip(),
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    encoded = {
        key: value.to(device)
        for key, value in encoded.items()
    }

    if encoded["input_ids"].shape[1] == 0:
        raise ValueError("Please enter some text.")

    pool = min(64, top_k * 8) if words_only else top_k

    with torch.no_grad():

        logits = resources["model"](
            **encoded
        ).logits[0, -1]

        probs = torch.softmax(logits, dim=-1)

        values, indices = torch.topk(
            probs,
            k=pool
        )

    predictions = []

    for value, index in zip(
        values.tolist(),
        indices.tolist()
    ):

        token_text = tokenizer.decode(
            [index],
            clean_up_tokenization_spaces=False
        )

        if words_only and not is_wordlike(token_text):
            continue

        predictions.append({
            "word": token_text.replace("\n", "\\n"),
            "probability": float(value),
            "percentage": round(float(value) * 100, 2),
            "unit": "token",
        })

        if len(predictions) >= top_k:
            break

    input_tokens = tokenizer.convert_ids_to_tokens(
        encoded["input_ids"][0].tolist()
    )

    return {
        "input_text": text,
        "tokens": input_tokens,
        "context_tokens": input_tokens[-12:],
        "unknown_tokens": [],
        "padded": 0,
        "predictions": predictions,
        "top_k_probability": round(
            sum(item["probability"] for item in predictions), 4
        ),
        "model": MODEL_CONFIG[model_key]["label"],
        "context_size": len(input_tokens),
        "prediction_unit": "token",
        "note": (
            "GPT-family models predict subword tokens, "
            "not necessarily complete words."
        ),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def predict(
    text: str,
    model_key: str = "lstm",
    top_k: int = DEFAULT_TOP_K,
    words_only: bool = True
):

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please provide some text.")

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or not 1 <= top_k <= MAX_TOP_K
    ):
        raise ValueError(
            f"top_k must be an integer between 1 and {MAX_TOP_K}."
        )

    if not isinstance(words_only, bool):
        raise ValueError("words_only must be true or false.")

    if model_key not in MODEL_CONFIG:
        raise ValueError("Invalid model selection.")

    if MODEL_CONFIG[model_key]["kind"] == "keras":

        return _custom_prediction(
            model_key,
            text,
            top_k,
            words_only
        )

    return _huggingface_prediction(
        model_key,
        text,
        top_k,
        words_only
    )
