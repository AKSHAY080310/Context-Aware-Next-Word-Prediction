const demoInput = document.getElementById("demoInput");
const demoList = document.getElementById("demoList");

let demoTimer = null;
let demoRequestId = 0;


function pickDemoText(prediction) {

    demoInput.value =
        demoInput.value.replace(/\s+$/, "") + " " + prediction.word + " ";

    runDemo();
}


async function runDemo() {

    const text = demoInput.value.trim();
    const requestId = ++demoRequestId;

    if (!text) {
        demoList.innerHTML = '<div class="empty-state">Type a few words.</div>';
        return;
    }

    try {

        const data = await getPrediction(text, "lstm", 5, true);

        if (requestId !== demoRequestId) {
            return;
        }

        renderSuggestionButtons(demoList, data.predictions, pickDemoText);

    } catch (error) {

        if (requestId !== demoRequestId) {
            return;
        }

        demoList.innerHTML =
            `<div class="empty-state error-state">${escapeHTML(error.message)}</div>`;
    }
}


demoInput.addEventListener("input", () => {

    clearTimeout(demoTimer);
    ++demoRequestId;
    demoTimer = setTimeout(runDemo, 450);
});


async function loadResults() {

    const body = document.getElementById("resultsBody");
    const lead = document.getElementById("resultsLead");

    try {

        const data = await getMetrics();

        lead.textContent =
            "Lower perplexity and higher top-k accuracy are better, " +
            "but only within one tokenizer and one evaluation protocol.";

        body.innerHTML = Object.values(data.models).map(model => `
            <tr>
                <td>${escapeHTML(model.name)}</td>
                <td class="num">${model.perplexity.toFixed(1)}</td>
                <td class="num">${model.top5.toFixed(1)}%</td>
                <td>${escapeHTML(model.unit)}s</td>
            </tr>
        `).join("");

    } catch (error) {

        lead.textContent = "Evaluation results are unavailable right now.";
    }
}


runDemo();
loadResults();
