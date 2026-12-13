# Model files

The trained weights are not stored in git (`*.keras` is ignored because the files are large). Put these files in this folder:

| File | Used by |
|---|---|
| `lstm_model.keras` | LSTM V3 |
| `lstm_word_to_id.pkl`, `lstm_id_to_word.pkl` | LSTM V3 vocabulary |
| `transformer_best1.keras` | Transformer V2 |
| `transformer_word_to_id.pkl`, `transformer_id_to_word.pkl` | Transformer V2 vocabulary |

The pickle files are already in the repository. `lstm_model.keras` should be the LSTM V3 checkpoint saved by `notebook/training.ipynb` (`best_next_word_lstm_v3.keras`), renamed.

GPT-2 and DistilGPT-2 need no files here. They are downloaded from Hugging Face on first use once `requirements-ai.txt` is installed.

The app reports which models are available at `/api/models` and in the workspace sidebar, including the name of any missing file.
