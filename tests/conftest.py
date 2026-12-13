"""Shared fixtures: tiny real Keras models so the API can be tested
without the trained weights (which are not stored in the repo)."""

import os
import pickle

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pytest
from tensorflow import keras

from backend.services import model_manager as mm

VOCAB = (
    ["<PAD>", "<UNK>"]
    + ["the", "future", "of", "artificial", "intelligence", "is", "a", "city"]
    + [",", ".", "``", "was", "The"]
)


def _build_lstm(vocab_size, context):
    return keras.Sequential([
        keras.Input(shape=(context,), dtype="int32"),
        keras.layers.Embedding(vocab_size, 8),
        keras.layers.LSTM(8),
        keras.layers.Dense(vocab_size, activation="softmax"),
    ])


def _build_tied(vocab_size, context):
    emb = keras.layers.Embedding(vocab_size, 8)
    inp = keras.Input(shape=(context,), dtype="int32")
    x = keras.layers.GlobalAveragePooling1D()(emb(inp))
    x = keras.layers.Dense(8)(x)
    logits = mm.TiedOutputLayer(embedding_layer=emb)(x)
    return keras.Model(inp, keras.layers.Softmax()(logits))


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("models")

    word_to_id = {word: idx for idx, word in enumerate(VOCAB)}
    id_to_word = {idx: word for word, idx in word_to_id.items()}

    for prefix in ("lstm", "transformer"):
        with open(path / f"{prefix}_word_to_id.pkl", "wb") as f:
            pickle.dump(word_to_id, f)
        with open(path / f"{prefix}_id_to_word.pkl", "wb") as f:
            pickle.dump(id_to_word, f)

    _build_lstm(len(VOCAB), 10).save(path / "lstm_model.keras")
    _build_tied(len(VOCAB), 32).save(path / "transformer_best1.keras")

    return path


@pytest.fixture()
def client(model_dir, monkeypatch):
    monkeypatch.setattr(mm, "MODEL_DIR", model_dir)
    monkeypatch.setattr(mm.model_manager, "_loaded", {})

    from backend.app import app

    app.config["TESTING"] = True
    return app.test_client()
