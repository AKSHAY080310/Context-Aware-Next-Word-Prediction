const textInput = document.getElementById("textInput");
const suggestionList = document.getElementById("suggestionList");
const suggestionMeta = document.getElementById("suggestionMeta");
const predictionStatus = document.getElementById("predictionStatus");
const wordCount = document.getElementById("wordCount");
const contextCount = document.getElementById("contextCount");
const tokenDisplay = document.getElementById("tokenDisplay");
const tokenLegend = document.getElementById("tokenLegend");
const contextWarning = document.getElementById("contextWarning");
const clearButton = document.getElementById("clearButton");
const topKSelect = document.getElementById("topKSelect");
const modelSelect = document.getElementById("modelSelect");
const wordsOnly = document.getElementById("wordsOnly");
const modelAvailability = document.getElementById("modelAvailability");
const modelNote = document.getElementById("modelNote");
const apiStatus = document.getElementById("apiStatus");

const MODEL_LABELS = {
    lstm: "Custom LSTM",
    transformer: "Custom Transformer V2",
    gpt2: "GPT-2",
    distilgpt2: "DistilGPT-2"
};

const HF_MODELS = ["gpt2", "distilgpt2"];

let debounceTimer = null;
let latestRequestId = 0;
let modelInfo = {};


function isHF() {
    return HF_MODELS.includes(modelSelect.value);
}


function isWordLike(token) {
    return /[\p{L}\p{N}]/u.test(token);
}


function updateWordCount() {

    const value = textInput.value.trim();

    wordCount.textContent =
        `${value ? value.split(/\s+/).length : 0} words`;
}


function resetOutputs(message = "Start typing to receive predictions.") {

    suggestionList.innerHTML =
        `<div class="empty-state">${escapeHTML(message)}</div>`;

    suggestionMeta.hidden = true;
    tokenDisplay.textContent = "No tokens yet.";
    tokenLegend.hidden = true;
    contextWarning.hidden = true;
    contextCount.textContent = "Context: 0 tokens";
    predictionStatus.textContent = "Waiting for input.";
}


function showLoading() {

    predictionStatus.textContent =
        `Processing with ${MODEL_LABELS[modelSelect.value]}…`;
}


function showError(message) {

    suggestionList.innerHTML =
        `<div class="empty-state error-state">${escapeHTML(message)}</div>`;

    suggestionMeta.hidden = true;
    predictionStatus.textContent = "Prediction failed.";
}


function renderContext(data) {

    tokenDisplay.innerHTML = "";

    const unknown = new Set(data.unknown_tokens || []);

    for (let i = 0; i < (data.padded || 0); i++) {

        // Cap the number of padding chips so a 32-token window stays readable.
        if (i >= 6) {
            const more = document.createElement("span");
            more.className = "token-chip is-pad";
            more.textContent = `+${data.padded - 6} pad`;
            tokenDisplay.appendChild(more);
            break;
        }

        const pad = document.createElement("span");
        pad.className = "token-chip is-pad";
        pad.textContent = "pad";
        tokenDisplay.appendChild(pad);
    }

    (data.context_tokens || []).forEach(token => {

        const chip = document.createElement("span");

        chip.className = "token-chip" + (unknown.has(token) ? " is-unknown" : "");
        chip.textContent = token;

        if (unknown.has(token)) {
            chip.title = "Not in this model's vocabulary, so it is read as <UNK>.";
        }

        tokenDisplay.appendChild(chip);
    });

    tokenLegend.hidden = false;

    contextCount.textContent =
        `Context: ${(data.context_tokens || []).length} tokens`;

    document.getElementById("contextWindow").textContent =
        data.context_size ? `${data.context_size} tokens` : "—";

    const notes = [];

    if (data.padded > 0) {
        notes.push(
            `Your text is shorter than this model's ${data.context_size}-token window, ` +
            "so the rest is padding. Suggestions are usually less reliable until you write more."
        );
    }

    if (unknown.size > 0) {
        notes.push(
            `${unknown.size === 1 ? "One word is" : unknown.size + " words are"} ` +
            "outside the vocabulary and read as <UNK>."
        );
    }

    contextWarning.textContent = notes.join(" ");
    contextWarning.hidden = notes.length === 0;
}


function renderPredictions(data) {

    if (!data.predictions || !data.predictions.length) {
        suggestionList.innerHTML =
            '<div class="empty-state">No suggestions were returned.</div>';
        suggestionMeta.hidden = true;
        return;
    }

    renderSuggestionButtons(suggestionList, data.predictions, acceptSuggestion);

    suggestionMeta.hidden = false;
    suggestionMeta.innerHTML = `
        <span>Top ${data.predictions.length} hold
            ${(data.top_k_probability * 100).toFixed(1)}% of the model's probability</span>
        <span>${data.latency_ms} ms</span>
    `;
}


function acceptSuggestion(prediction) {

    const token = prediction.word;
    const current = textInput.value;

    if (isHF()) {
        // GPT tokens carry their own leading space.
        textInput.value = current + token;
    } else if (!isWordLike(token)) {
        // Punctuation attaches to the previous word.
        textInput.value = current.replace(/\s+$/, "") + token + " ";
    } else {
        textInput.value = current + (/\s$/.test(current) || !current ? "" : " ") + token + " ";
    }

    updateWordCount();
    textInput.focus();
    requestPrediction();
}


function updateModelPanel(key) {

    document.getElementById("activeModel").textContent = MODEL_LABELS[key];
    document.getElementById("navModel").textContent = MODEL_LABELS[key];

    document.getElementById("modelDescription").textContent =
        HF_MODELS.includes(key)
            ? "Pretrained causal language model (subword tokens)"
            : "Custom-trained word-level model";

    document.getElementById("suggestionTitle").textContent =
        HF_MODELS.includes(key) ? "Next-token suggestions" : "Next-word suggestions";

    modelNote.textContent = HF_MODELS.includes(key)
        ? "GPT-family models predict subword tokens, which may be parts of words."
        : "Words outside this model's vocabulary are read as <UNK>.";

    const size = modelInfo[key] && modelInfo[key].context_size;

    document.getElementById("contextWindow").textContent =
        size ? `${size} tokens` : "—";
}


async function requestPrediction() {

    const text = textInput.value.trim();
    const requestId = ++latestRequestId;

    updateWordCount();

    if (!text) {
        resetOutputs();
        return;
    }

    showLoading();

    try {

        const data = await getPrediction(
            text,
            modelSelect.value,
            Number(topKSelect.value),
            wordsOnly.checked
        );

        if (requestId !== latestRequestId) {
            return;
        }

        renderPredictions(data);
        renderContext(data);

        predictionStatus.textContent = `Prediction completed using ${data.model}.`;

    } catch (error) {

        if (requestId !== latestRequestId) {
            return;
        }

        showError(error.message);
    }
}


function schedulePrediction() {

    clearTimeout(debounceTimer);
    ++latestRequestId;

    debounceTimer = setTimeout(requestPrediction, 450);
}


function renderAvailability(models) {

    modelAvailability.innerHTML = "";

    Object.entries(models).forEach(([key, info]) => {

        const row = document.createElement("li");

        const state = info.available
            ? `<span class="badge ok">ready${info.loaded ? " · loaded" : ""}</span>`
            : `<span class="badge off" title="${escapeHTML(info.reason || "")}">unavailable</span>`;

        row.innerHTML = `<span>${escapeHTML(info.label)}</span>${state}`;
        modelAvailability.appendChild(row);

        const option = modelSelect.querySelector(`option[value="${key}"]`);

        if (option) {
            option.disabled = !info.available;

            if (!info.available) {
                option.textContent = `${MODEL_LABELS[key]} (unavailable)`;
            }
        }
    });
}


async function init() {

    const initial = document.body.dataset.initialModel;

    if (initial && MODEL_LABELS[initial]) {
        modelSelect.value = initial;
    }

    updateModelPanel(modelSelect.value);

    try {

        const data = await getModels();

        modelInfo = data.models;

        renderAvailability(modelInfo);
        updateModelPanel(modelSelect.value);

        const current = modelInfo[modelSelect.value];

        apiStatus.textContent = "API connected";

        if (current && !current.available) {
            predictionStatus.textContent =
                current.reason || "This model is not available.";
        } else {
            predictionStatus.textContent = "Ready. Start typing.";
        }

    } catch (error) {

        apiStatus.textContent = "API unavailable";
        modelAvailability.innerHTML = "<li>Backend unavailable.</li>";
        predictionStatus.textContent = "Cannot connect to the backend.";
    }
}


textInput.addEventListener("input", schedulePrediction);

[topKSelect, wordsOnly].forEach(control =>
    control.addEventListener("change", () => {
        if (textInput.value.trim()) {
            requestPrediction();
        }
    })
);

modelSelect.addEventListener("change", () => {

    updateModelPanel(modelSelect.value);

    // Keep the address bar in step with the chosen model.
    history.replaceState(null, "", `/workspace/${modelSelect.value}`);

    if (textInput.value.trim()) {
        requestPrediction();
    }
});

clearButton.addEventListener("click", () => {

    clearTimeout(debounceTimer);
    ++latestRequestId;

    textInput.value = "";
    updateWordCount();
    resetOutputs();
    textInput.focus();
});

init();
