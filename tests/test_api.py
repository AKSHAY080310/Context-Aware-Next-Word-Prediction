import math

import numpy as np
import pytest

from backend.services import prediction_service as ps
from backend.services.model_manager import MODEL_CONFIG


def post(client, **body):
    return client.post("/api/predict", json=body)


# ---------------------------------------------------------------- pages ----

@pytest.mark.parametrize("path", [
    "/", "/workspace", "/workspace/lstm", "/workspace/transformer",
    "/workspace/gpt2", "/workspace/distilgpt2", "/comparison", "/explanation",
])
def test_pages_render(client, path):
    assert client.get(path).status_code == 200


def test_unknown_model_page_is_404(client):
    assert client.get("/workspace/bert").status_code == 404


# ------------------------------------------------------------ prediction ----

@pytest.mark.parametrize("model", ["lstm", "transformer"])
def test_custom_models_predict(client, model):
    response = post(client, text="The future of artificial intelligence is",
                    model=model, top_k=3)
    data = response.get_json()

    assert response.status_code == 200
    assert len(data["predictions"]) == 3
    assert data["prediction_unit"] == "word"
    assert data["latency_ms"] >= 0

    probs = [p["probability"] for p in data["predictions"]]
    assert probs == sorted(probs, reverse=True)
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_special_tokens_never_suggested(client):
    data = post(client, text="the future", top_k=10).get_json()
    words = {p["word"] for p in data["predictions"]}

    assert not words & {"<PAD>", "<UNK>"}


def test_words_only_hides_punctuation(client):
    shown = post(client, text="the future", top_k=10,
                 words_only=True).get_json()["predictions"]
    raw = post(client, text="the future", top_k=10,
               words_only=False).get_json()["predictions"]

    assert all(ps.is_wordlike(p["word"]) for p in shown)
    assert any(not ps.is_wordlike(p["word"]) for p in raw)


def test_short_input_reports_padding(client):
    data = post(client, text="the future", model="lstm").get_json()

    assert data["padded"] == MODEL_CONFIG["lstm"]["context_size"] - 2


def test_unknown_words_are_reported(client):
    data = post(client, text="the zxqvbn is").get_json()

    assert data["unknown_tokens"] == ["zxqvbn"]


def test_capitalised_word_falls_back_to_lowercase(client):
    # "Future" is not in the vocabulary, "future" is.
    data = post(client, text="The Future").get_json()

    assert data["unknown_tokens"] == []


# ------------------------------------------------------------ validation ----

@pytest.mark.parametrize("body", [
    {"text": ""},
    {"text": "   "},
    {"text": "hello", "top_k": 0},
    {"text": "hello", "top_k": 11},
    {"text": "hello", "top_k": True},
    {"text": "hello", "top_k": "5"},
    {"text": "hello", "model": "bert"},
    {"text": "hello", "model": 5},
    {"text": "hello", "words_only": "yes"},
])
def test_bad_requests_return_400(client, body):
    assert post(client, **body).status_code == 400


# --------------------------------------------------- health and metrics ----

def test_health_reports_files_and_reasons(client):
    data = client.get("/api/health").get_json()

    assert data["models"]["lstm"]["available"] is True
    assert data["models"]["transformer"]["available"] is True


def test_missing_model_files_are_reported(client, monkeypatch, tmp_path):
    from backend.services import model_manager as mm

    monkeypatch.setattr(mm, "MODEL_DIR", tmp_path)
    data = client.get("/api/models").get_json()["models"]

    assert data["lstm"]["available"] is False
    assert "lstm_model.keras" in data["lstm"]["reason"]


def test_metrics_include_perplexity(client):
    data = client.get("/api/metrics").get_json()
    lstm = data["models"]["lstm"]

    assert lstm["perplexity"] == pytest.approx(math.exp(lstm["test_loss"]), abs=0.1)
    assert "comparability_note" in data


# --------------------------------------------------------- unit helpers ----

def test_as_probabilities_handles_logits():
    logits = np.array([2.0, 1.0, -1.0])
    probs = ps._as_probabilities(logits)

    assert probs.sum() == pytest.approx(1.0)
    assert np.argmax(probs) == 0


def test_as_probabilities_leaves_softmax_untouched():
    probs = np.array([0.7, 0.2, 0.1])

    assert np.allclose(ps._as_probabilities(probs), probs)


@pytest.mark.parametrize("token,expected", [
    ("word", True), ("3", True), ("'s", True),
    (",", False), ("``", False), ("''", False), ("...", False),
])
def test_is_wordlike(token, expected):
    assert ps.is_wordlike(token) is expected


def test_model_order_is_preserved_in_json(client):
    keys = list(client.get("/api/metrics").get_json()["models"])

    assert keys == ["lstm", "transformer", "gpt2", "distilgpt2"]
    assert list(client.get("/api/models").get_json()["models"]) == keys
