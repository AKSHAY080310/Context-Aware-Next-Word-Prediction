const API_BASE_URL = "/api";


async function requestJSON(path, options) {

    const response = await fetch(`${API_BASE_URL}${path}`, options);

    let data = null;

    try {
        data = await response.json();
    } catch (error) {
        // Non-JSON response (server crashed or proxy error).
    }

    if (!response.ok) {
        throw new Error(
            (data && data.error) || `Request failed (${response.status}).`
        );
    }

    return data;
}


function getPrediction(text, model = "lstm", topK = 5, wordsOnly = true) {

    return requestJSON("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            text: text,
            model: model,
            top_k: Number(topK),
            words_only: Boolean(wordsOnly)
        })
    });
}


function getModels() {
    return requestJSON("/models");
}


function getMetrics() {
    return requestJSON("/metrics");
}


function checkBackendHealth() {
    return requestJSON("/health");
}


function escapeHTML(value) {

    return String(value).replace(/[&<>"']/g, character => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[character]);
}


/* Shared renderer for a ranked list of predictions (workspace + home page). */
function renderSuggestionButtons(container, predictions, onPick) {

    container.innerHTML = "";

    const top = Math.max(...predictions.map(p => p.percentage), 0.0001);

    predictions.forEach((prediction, index) => {

        const button = document.createElement("button");

        button.type = "button";
        button.className = "suggestion-item";
        button.style.setProperty("--bar", (prediction.percentage / top) * 100);

        const word = prediction.word;
        const hasLeadingSpace = prediction.unit === "token" && word.startsWith(" ");

        button.innerHTML = `
            <span class="suggestion-rank">${index + 1}</span>
            <span class="suggestion-word">${hasLeadingSpace ? '<span class="space-mark" aria-hidden="true">␣</span>' : ""}${escapeHTML(hasLeadingSpace ? word.slice(1) : word)}</span>
            <span class="suggestion-probability">${Number(prediction.percentage).toFixed(2)}%</span>
        `;

        if (onPick) {
            button.addEventListener("click", () => onPick(prediction));
        }

        container.appendChild(button);
    });
}
