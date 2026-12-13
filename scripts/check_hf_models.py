"""Manual check that GPT-2 / DistilGPT-2 can be loaded.

Not a pytest test (it downloads weights). Run from the project root:
    python -m scripts.check_hf_models
Requires: pip install -r requirements-ai.txt
"""

from backend.services.model_manager import model_manager

for key in ("gpt2", "distilgpt2"):
    print(f"\nLoading {key} ...")

    loaded = model_manager.get(key)

    print("  tokenizer:", loaded["tokenizer"].__class__.__name__)
    print("  model    :", loaded["model"].__class__.__name__)
    print("  device   :", loaded["device"])

print("\nBoth Hugging Face models loaded successfully.")
