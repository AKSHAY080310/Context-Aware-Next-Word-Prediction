# ContextAI: Context-Aware Next-Word Prediction

A web app and an NLP experiment in one repository. It predicts the next word of a sentence with four language models and shows, for each prediction, what the model actually saw: which words were in its vocabulary, how much of its context window was filled, and how confident it was.

| Model | Type | Predicts | Context | Vocabulary |
|---|---|---|---|---|
| LSTM V3 | Custom, trained here | words | 10 | 84,352 |
| Transformer V2 | Custom, trained here | words | 32 | 25,000 |
| GPT-2 | Pretrained (Hugging Face) | subword tokens | 1,024 | 50,257 |
| DistilGPT-2 | Pretrained (Hugging Face) | subword tokens | 1,024 | 50,257 |

The data pipeline (cleaning, tokenization, vocabulary, context windows, training and testing) is in `notebook/`. The Flask API and the web interface are in `backend/` and `frontend/`.

## Results

Test results as recorded in `backend/metrics.json`. Perplexity is `exp(test loss)`.

| Model | Test loss | Perplexity | Top-1 | Top-5 | Top-10 |
|---|---|---|---|---|---|
| LSTM V3 | 6.3537 | 574.6 per word | 19.55% | 36.19% | 42.68% |
| Transformer V2 | 4.8137 | 123.2 per word | 23.73% | 45.41% | 53.83% |
| GPT-2 | 3.9978 | 54.5 per token | 29.90% | 53.45% | 61.59% |
| DistilGPT-2 | 4.2552 | 70.5 per token | 27.39% | 49.83% | 58.12% |

**These rows are not a ranking.** The models use different tokenizers and vocabularies: 84,352 words for the LSTM, 25,000 for the Transformer (both map unseen words to `<UNK>`), and 50,257 subword tokens for GPT-2 (scored on the first continuation token). A smaller vocabulary with more `<UNK>` targets makes loss and top-k accuracy look better, so the gap between the LSTM and the Transformer cannot be credited to the architecture alone until both are scored under one protocol. The Model Lab page says the same thing next to the numbers.

Top-1 accuracy is low for every model because many words can follow any context. That is why perplexity and top-k accuracy are reported.

## Quick start

Requires Python 3.10 to 3.12 (developed and tested on 3.12).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put the trained model files in `backend/models/` (see [backend/models/README.md](backend/models/README.md)), then run from the project root:

```bash
python -m backend.app
```

Open http://127.0.0.1:5000.

To enable GPT-2 and DistilGPT-2 as well (large download, weights are fetched from Hugging Face on first use):

```bash
pip install -r requirements-ai.txt
```

Optional environment variables: `HOST`, `PORT`, and `FLASK_DEBUG=1` for development.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/predict` | Next-word predictions |
| GET | `/api/models` | Which models are available, and why not |
| GET | `/api/metrics` | Evaluation results shown in the Model Lab |
| GET | `/api/health` | Service status |

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The future of artificial intelligence is", "model": "lstm", "top_k": 5, "words_only": true}'
```

The response lists `predictions` (word, probability, percentage), the `context_tokens` the model read, any `unknown_tokens` that were read as `<UNK>`, how many positions were `padded`, and `latency_ms`.

## Project structure

```
backend/
  app.py                   Flask app and page routes
  routes/prediction.py     /api endpoints
  services/
    model_manager.py       lazy model loading and availability checks
    prediction_service.py  tokenization, inference, filtering
    metrics.py             reads metrics.json
  metrics.json             evaluation results (single source of truth)
  models/                  model weights and vocabularies (see README there)
frontend/
  pages/                   home, models, predict, model_comparison, model_explanation
  css/  js/
notebook/                  data cleaning, tokenization, encoding, LSTM training
tests/                     pytest suite (runs without the real weights)
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests build tiny real Keras models, so they exercise the full request path without the trained weights. The GPT-2 path needs the real Hugging Face models and is checked manually with `python -m scripts.check_hf_models`.

## Notebooks

Run in this order (they were written for Google Colab and use `files.upload()` to move data between steps):

1. `data_cleaning.ipynb`: WikiText-2 cleaning
2. `tokenization.ipynb`: NLTK tokenization
3. `encoding.ipynb`: vocabulary, `<UNK>` handling, context windows
4. `training.ipynb`: LSTM V1 to V3, evaluation, perplexity summary

## Known limitations

- **Closed vocabulary.** The custom models cannot predict or read words outside their vocabulary. About 4.7% of LSTM test tokens are `<UNK>`, and those targets count in the reported loss and accuracy.
- **Short inputs.** The LSTM was trained only on full 10-word windows, so left-padding for shorter input is a situation it never saw. The workspace shows when padding is used. Predictions are steadier once the window is full.
- **Evaluation is not yet like for like** across models (see Results).
- **Case.** Both custom vocabularies are case-sensitive. The app falls back to the lower-case form of a word when the typed form is unknown.
- **No hosted demo yet.** Weights are not stored in the repository.

## Roadmap

- Score all four models on the same words under one protocol
- Publish the weights (GitHub Releases or the Hugging Face Hub) and add a download script
- Add the Transformer V2 training notebook to `notebook/`
- Deploy a public demo
