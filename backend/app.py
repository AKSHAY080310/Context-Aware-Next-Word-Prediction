import os
from pathlib import Path

from flask import Flask, abort, jsonify, render_template

from backend.routes.prediction import prediction_bp

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

MODEL_KEYS = ("lstm", "transformer", "gpt2", "distilgpt2")

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path="",
    template_folder=str(FRONTEND_DIR / "pages"),
)

# Keep model order (lstm, transformer, gpt2, distilgpt2) in JSON responses.
app.json.sort_keys = False

app.register_blueprint(prediction_bp)


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/workspace")
def workspace():
    return render_template("models.html")


@app.route("/workspace/<model_key>")
def model_workspace(model_key):
    if model_key not in MODEL_KEYS:
        abort(404)

    return render_template("predict.html", initial_model=model_key)


@app.route("/comparison")
def comparison():
    return render_template("model_comparison.html")


@app.route("/explanation")
def explanation():
    return render_template("model_explanation.html")


@app.errorhandler(404)
def page_not_found(error):
    return jsonify({"error": "Page not found."}), 404


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        # Debug mode exposes an interactive debugger: opt in explicitly.
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
    )
