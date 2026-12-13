let METRICS = null;

const tbody = document.getElementById("comparisonBody");
const select = document.getElementById("metricModelSelect");


const pct = value => `${value.toFixed(2)}%`;
const num = value => value.toLocaleString("en-US");


function metricCells(model) {

    return `
        <td class="num">${model.test_loss.toFixed(4)}</td>
        <td class="num">${model.perplexity.toFixed(1)}</td>
        <td class="num">${pct(model.top1)}</td>
        <td class="num">${pct(model.top5)}</td>
        <td class="num">${pct(model.top10)}</td>
    `;
}


function renderTables() {

    tbody.innerHTML = Object.entries(METRICS.models).map(([key, model]) => `
        <tr data-model="${key}">
            <td>
                ${escapeHTML(model.name)}
                <span class="sub">${escapeHTML(model.eval_protocol)}</span>
            </td>
            <td>${escapeHTML(model.unit)}</td>
            <td class="num">${num(model.vocab_size)}</td>
            <td class="num">${num(model.context)}</td>
            ${metricCells(model)}
        </tr>
    `).join("");

    const runs = METRICS.lstm_experiments || [];

    document.getElementById("lstmBody").innerHTML = runs.map(run => `
        <tr>
            <td>${escapeHTML(run.name)}<span class="sub">${escapeHTML(run.note || "")}</span></td>
            <td class="num">${run.test_loss.toFixed(4)}</td>
            <td class="num">${run.perplexity.toFixed(1)}</td>
            <td class="num">${pct(run.top1)}</td>
            <td class="num">${pct(run.top5)}</td>
            <td class="num">${pct(run.top10)}</td>
        </tr>
    `).join("");

    if (runs.length > 1) {

        const ppl = runs.map(run => run.perplexity);
        const spread = (Math.max(...ppl) / Math.min(...ppl) - 1) * 100;

        document.getElementById("lstmNote").textContent =
            `Perplexity stays within about ${spread.toFixed(0)}% across the three runs, ` +
            "so these changes made little practical difference.";
    }
}


function updateSummary() {

    const key = select.value;
    const model = METRICS.models[key];

    document.getElementById("metricLoss").textContent = model.test_loss.toFixed(4);
    document.getElementById("metricPerplexity").textContent = model.perplexity.toFixed(1);
    document.getElementById("metricTop1").textContent = pct(model.top1);
    document.getElementById("metricTop5").textContent = pct(model.top5);

    document.querySelectorAll(".selected-model-name").forEach(element => {
        element.textContent = `${model.name} · per ${model.unit}`;
    });

    tbody.querySelectorAll("tr").forEach(row => {
        row.classList.toggle("highlight-row", row.dataset.model === key);
    });
}


async function init() {

    try {

        METRICS = await getMetrics();

    } catch (error) {

        document.getElementById("comparabilityNote").textContent =
            "Could not load evaluation results from the backend.";

        return;
    }

    document.getElementById("comparabilityNote").innerHTML =
        "<strong>Read before comparing rows.</strong> " +
        escapeHTML(METRICS.comparability_note);

    renderTables();
    updateSummary();
}


select.addEventListener("change", () => METRICS && updateSummary());

init();
