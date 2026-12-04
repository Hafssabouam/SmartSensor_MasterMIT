"use strict";
const $ = (id) => document.getElementById(id);
const {project, page} = document.body.dataset;
const api = (path, params = {}, options) => request("/api/" + project + "/" + path + "?" + new URLSearchParams(params), options);
const fmt = (value) => typeof value === "number" ? value.toLocaleString("fr-FR", {maximumSignificantDigits: 8}) : value ?? "—";

async function request(url, options) {
    const response = await fetch(url, options);
    if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(typeof body.detail === "string" ? body.detail : "Requête invalide ou service indisponible (" + response.status + ").");
    }
    return response.headers.get("content-type").includes("json") ? response.json() : response.text();
}

function error(message = "") {
    $("error").textContent = message;
    $("error").hidden = !message;
}

const run = (action) => async (...args) => {
    try { error(); await action(...args); }
    catch (failure) { error(failure.message); }
};

function element(tag, text, parent) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (parent) parent.append(node);
    return node;
}

function options(id, values) {
    const select = $(id);
    select.replaceChildren(...Object.entries(values).map(([key, label]) => new Option(label, key)));
}

function table(id, rows, columns = Object.keys(rows[0] || {}), sort) {
    const container = $(id);
    container.replaceChildren();
    if (!rows.length) { element("p", "Aucune ligne disponible.", container); return; }
    const viewport = element("div", undefined, container);
    viewport.className = "scroll";
    const grid = element("table", undefined, viewport);
    const headers = grid.createTHead().insertRow();
    for (const column of columns) {
        const cell = element("th", sort ? undefined : column, headers);
        if (sort) element("button", column, cell).onclick = run(() => sort(column));
    }
    const body = grid.createTBody();
    for (const row of rows) {
        const line = body.insertRow();
        for (const column of columns) line.insertCell().textContent = fmt(row[column]);
    }
}

function card(value, label) {
    const item = element("div", undefined, $("general"));
    item.className = "panel";
    element("strong", fmt(value), item);
    element("span", label, item);
}

function plot(id, traces, title, extras = {}) {
    return Plotly.react($(id), traces, {title: {text: title}, height: 300, margin: {t: 48, b: 54, l: 75, r: 28},
        legend: {orientation: "h", y: -0.24}, colorway: ["#155ee8", "#088486", "#ae431d", "#7652b7"],
        font: {family: "Segoe UI, sans-serif", color: "#142942"}, ...extras},
        {responsive: true, displaylogo: false});
}

function line(rows, key, label) {
    return {x: rows.map((row) => row.position), y: rows.map((row) => row[key]),
        type: "scatter", mode: "lines", name: label, connectgaps: false};
}

async function home() {
    const data = Object.values(await request("/api/projects"));
    card(data.length, "Projets intégrés");
    card(data.reduce((sum, item) => sum + item.targets, 0), "Grandeurs estimées");
    card(data.reduce((sum, item) => sum + item.models, 0), "Options de prédiction");
}

async function dashboard() {
    const [profile, models] = await Promise.all([api("profile"), api("models")]);
    card(profile.count, "Observations du dataset");
    card(profile.columns.length, "Colonnes disponibles");
    card(Object.keys(models).length, "Options de prédiction");
    table("partitions", Object.entries(profile.partitions).map(([label, value]) =>
        typeof value === "object" ? {Périmètre: label, ...value} : {Périmètre: label, Observations: value}));
}

async function dataset() {
    const profile = await api("profile");
    let offset = 0, order = "", descending = false, revision = 0;
    const load = async () => {
        const token = ++revision;
        const data = await api("data", {offset, order, descending, search: $("search").value});
        if (token !== revision) return;
        table("observations", data.rows, profile.columns, async (column) => {
            descending = column === order && !descending;
            order = column; offset = 0;
            await load();
        });
        $("pagination").textContent = data.total ? (offset + 1) + "–" + Math.min(offset + 25, data.total) + " / " + data.total : "0 résultat";
        $("previous").disabled = offset === 0;
        $("next").disabled = offset + 25 >= data.total;
    };
    $("search").oninput = run(async () => { offset = 0; await load(); });
    $("previous").onclick = run(async () => { offset -= 25; await load(); });
    $("next").onclick = run(async () => { offset += 25; await load(); });
    table("summary", profile.stats.map((row) => ({...row, Manquantes: profile.missing[row.variable], Sentinelles: profile.invalid[row.variable]})));
    options("variable", Object.fromEntries(profile.numeric.map((name) => [name, name])));
    const plotVariable = run(async () => {
        const column = $("variable").value;
        const rows = await api("variable", {column});
        if ($("variable").value !== column) return;
        await Promise.all([
            plot("distribution", [{type: "histogram", x: rows.map((row) => row.value)}], "Distribution"),
            plot("timeline", [line(rows, "value", column)], "Évolution dans l’ordre des observations"),
        ]);
    });
    $("variable").onchange = plotVariable;
    await Promise.all([load(), plotVariable(), plot("matrix", [{
        type: "heatmap", x: profile.numeric, y: profile.numeric,
        z: profile.correlation.map((row) => profile.numeric.map((name) => row[name])),
        zmin: -1, zmax: 1, colorscale: "RdBu",
    }], "Corrélation de Pearson", {height: 540, margin: {l: 130, b: 130, t: 45, r: 20}})]);
}

function savedPredictions() {
    return JSON.parse(sessionStorage.getItem("predictions:" + project) || "[]");
}

function bindExport(history) {
    $("export").disabled = !history.length;
    $("export").onclick = () => {
        const fields = [...new Set(history.flatMap((result) => Object.keys(result.inputs)))];
        const quote = (value) => '"' + String(value ?? "").replaceAll('"', '""') + '"';
        const rows = [["modèle", "cible", "estimation", "unité", ...fields],
            ...history.map((row) => [row.model, row.target, row.estimate, row.unit, ...fields.map((field) => row.inputs[field])])];
        const url = URL.createObjectURL(new Blob(["\uFEFF" + rows.map((row) => row.map(quote).join(",")).join("\r\n")], {type: "text/csv;charset=utf-8"}));
        const link = element("a");
        Object.assign(link, {href: url, download: "predictions-smartsensor.csv"});
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 500);
    };
}

async function prediction() {
    if (!$("prediction")) return;
    options("model", await api("models"));
    const history = savedPredictions();
    const model = () => $("model").value;
    const populate = async (withIndex) => {
        const selected = model();
        const index = $("sample-index").value;
        const [info, sample] = await Promise.all([
            api("model", {model: selected}),
            api("sample", withIndex && index !== "" ? {model: selected, index} : {model: selected}),
        ]);
        if (selected !== model()) return;
        $("sample-index").value = sample.index;
        $("sample-info").textContent = "Échantillon " + sample.index + " · cible mesurée " + fmt(sample.measured) + " " + info.unit;
        $("architecture").textContent = [info.type, info.layers?.join(" → "), info.activation,
            info.parameters ? info.parameters + " paramètres" : "", ...info.transforms].filter(Boolean).join(" · ");
        $("fields").replaceChildren();
        for (const column of info.columns) {
            const label = element("label", column, $("fields"));
            const input = element("input", undefined, label);
            Object.assign(input, {type: "number", name: column, step: "any", required: true, value: sample.values[column]});
        }
        $("estimate").textContent = "";
    };
    $("model").onchange = run(async () => {
        $("fields").replaceChildren();
        await populate(false);
    });
    $("sample").onclick = run(() => populate(true));
    $("prediction").onsubmit = run(async (event) => {
        event.preventDefault();
        if (!$("fields").children.length) return;
        const values = Object.fromEntries([...new FormData(event.target)].map(([name, value]) => [name, Number(value)]));
        const selected = model();
        const result = await api("predict", {}, {method: "POST", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({model: selected, values})});
        history.push(result);
        sessionStorage.setItem("predictions:" + project, JSON.stringify(history));
        $("export").disabled = false;
        if (selected === model()) $("estimate").textContent = fmt(result.estimate) + " " + result.unit + " · " + result.target;
    });
    bindExport(history);
    await populate(false);
}

async function comparison() {
    const [metrics, config] = await Promise.all([api("comparison"), api("series")]);
    options("target", Object.fromEntries(config.targets.map((name) => [name, name])));
    const draw = async () => {
        const target = $("target").value;
        const rows = metrics[target] || metrics[Object.keys(metrics)[0]];
        table("metrics", rows);
        const columns = Object.keys(rows[0]).filter((key) => rows.some((row) => typeof row[key] === "number")
            && /rmse|mae|r2|^r$|biais/i.test(key));
        options("metric", Object.fromEntries(columns.map((name) => [name, name])));
        const bar = async () => {
            const metric = $("metric").value;
            if (!metric) return;
            const category = Object.keys(rows[0]).find((key) => /mod.le/i.test(key)) || Object.keys(rows[0])[0];
            const group = Object.keys(rows[0]).find((key) => /partit|jeu|split/i.test(key));
            const groups = group ? [...new Set(rows.map((row) => row[group]))] : [""];
            await plot("metric-chart", groups.map((value) => {
                const points = group ? rows.filter((row) => row[group] === value) : rows;
                return {type: "bar", x: points.map((row) => row[category]), y: points.map((row) => row[metric]), name: value};
            }), metric, {barmode: "group"});
        };
        $("metric").onchange = run(bar);
        await bar();
        const data = await api("series", {target});
        if ($("target").value !== target) return;
        $("source").textContent = data.source;
        const estimates = Object.keys(data.rows[0] || {}).filter((key) => !["position", "mesure"].includes(key));
        await Promise.all([
            plot("timeline", [line(data.rows, "mesure", "Mesure"), ...estimates.map((key) => line(data.rows, key, key))], "Mesuré et estimé"),
            plot("residual", estimates.map((key) => ({...line(data.rows, key, key),
                y: data.rows.map((row) => row.mesure == null || row[key] == null ? null : row.mesure - row[key])})), "Résidus · mesure moins estimation"),
        ]);
    };
    $("target").onchange = run(draw);
    await draw();
}

async function supervision() {
    const config = await api("series");
    options("target", Object.fromEntries(config.targets.map((target) => [target, target])));
    options("scenario", Object.fromEntries(config.scenarios.map((scenario) =>
        [scenario, {historique: "Historique", bruit: "Bruit simulé", biais: "Biais simulé",
            derive: "Dérive simulée", gel: "Blocage simulé", maintenance: "Maintenance simulée"}[scenario]])));
    let rows = [], cursor = 0, timer, revision = 0;
    function pause() { clearInterval(timer); timer = undefined; }
    async function draw() {
        const current = rows.slice(Math.max(0, cursor - 500), cursor);
        const row = current.at(-1);
        const alarm = row?.alarme && row.alarme !== "False" ? " · Alarme " + (row.alarme === true ? "active" : row.alarme) : "";
        $("status").textContent = cursor + " / " + rows.length + alarm + (row?.mode ? " · Source " + row.mode : "");
        const simulated = $("scenario").value !== "historique";
        const measures = [line(current, "mesure", "Mesure historique"), line(current, "estimation", "Estimation archivée")];
        if (simulated) measures.push(line(current, "analyseur", "Analyseur perturbé · simulation"));
        const keys = ["cusum", "cusum_plus", "cusum_moins"].filter((key) => key in (rows[0] || {}));
        const alarms = current.filter((point) => point.alarme && point.alarme !== "False");
        const control = keys.map((key) => line(current, key, key));
        if (alarms.length) control.push({type: "scatter", mode: "markers", name: "Alarme",
            x: alarms.map((point) => point.position), y: alarms.map((point) => Math.max(...keys.map((key) => point[key] || 0))),
            marker: {color: "#b32243", size: 8}});
        await Promise.all([
            plot("timeline", measures, simulated ? "Scénario simulé sur historique" : "Mesure et estimation"),
            plot("residual", [line(current, "residu", "Résidu")], "Résidu de l’analyseur"),
            plot("cusum", control, "CUSUM et alarmes"),
        ]);
    }
    const load = run(async () => {
        pause();
        const token = ++revision;
        $("play").disabled = true;
        const data = await api("series", {target: $("target").value, scenario: $("scenario").value, replay: true});
        if (token !== revision) return;
        rows = data.rows;
        cursor = 0;
        $("source").textContent = (data.scenario === "historique" ? "Historique · " : "Simulation · ") + data.source;
        $("play").disabled = false;
        await draw();
    });
    $("target").onchange = $("scenario").onchange = load;
    $("play").onclick = () => {
        if (timer !== undefined || !rows.length) return;
        if (cursor >= rows.length) cursor = 0;
        timer = setInterval(run(async () => {
            cursor = Math.min(rows.length, cursor + Number($("speed").value));
            if (cursor >= rows.length) pause();
            await draw();
        }), 170);
    };
    $("pause").onclick = pause;
    $("reset").onclick = run(async () => { pause(); cursor = 0; await draw(); });
    await load();
}

const notes = {
    soft_sensor: ["Audit des mesures de CO et des résistances.", "Détection statistique et bilan avant/après sur Train.",
        "Étude des décalages et régresseurs résistifs au pas courant.", "Ajustement affine par moindres carrés.",
        "Sélection de l’architecture MLP et arrêt anticipé.", "Comparaison sur le test chronologique et analyse des résidus.",
        "Rejeu CUSUM calibré sur Validation et scénarios simulés.", "Sensibilité aux graines et rapport scientifique."],
    methane: ["Exploration des mesures et contrôle des partitions.", "Alertes Hampel et 3σ consignées sans correction.",
        "Sept entrées et horizon de six lignes avec purge aux frontières.", "Régression linéaire de référence.",
        "MLP à une couche cachée avec standardisation et choix sur Validation.", "Comparaison avec la persistance sur Test.",
        "CUSUM sur résidus calibrés et scénarios de panne simulés.", "Robustesse sur cinq graines et synthèse."],
    air_quality: ["Séries horaires UCI et quatre cibles.", "Code -200, diagnostics historiques et exclusion causale dans la révision.",
        "Régresseurs courants et retards causaux pour les candidats dynamiques.", "Moindres carrés par gaz.",
        "MLP, Ridge polynomial et arbres évalués sur Validation.", "Contrôle historique par gaz et critères archivés.",
        "CUSUM sur segments contigus et scénarios simulés.", "Rapports révisés et campagnes historiques."],
    master_mit: ["Mesures par expérience et par session, dataset actif undermodilation.",
        "Construction des maximas des seize capteurs et découpage par sessions.", "Seize maxima comme variables explicatives.",
        "Régression linéaire parmi les candidats.", "Forêt aléatoire et MLP, avec sélection d’architecture.",
        "Métriques par pli, hors pli et sur le bloc de contrôle.", "Traces CUSUM et synthèses des pannes simulées.",
        "Synthèse par cible et compromis sur le seuil."],
};

const patterns = {
    air_quality: [/01_exploration|AirQualityUCI/, /02_detecteurs|metriques.json/, /03_correl/, /comparaison_|rapport/, /05_|comparaison_/, /06_|predictions_|metriques/, /07_|metriques/, /rapport|campagne/],
    master_mit: [/data\/raw/, /undermodilation|supervision_par_batch/, /undermodilation/, /Linear_Regression|performances_globales/,
        /MLP_|Random_Forest|choix_neurones/, /predictions|resultats_folds|metriques_controle|reel_vs_prediction/,
        /cusum|supervision_|pannes_/, /verdict_|compromis_|meilleurs_modeles/],
};

async function library() {
    if ($("export")) bindExport(savedPredictions());
    const paths = await api("artifacts");
    const preview = run(async (path, href) => {
        const panel = $("preview-panel");
        const view = $("preview");
        panel.hidden = false;
        $("preview-title").textContent = path.split("/").at(-1);
        view.replaceChildren();
        if (/\.png$/i.test(path)) {
            Object.assign(element("img", undefined, view), {src: href, alt: $("preview-title").textContent});
        } else if (/\.pdf$/i.test(path)) {
            Object.assign(element("iframe", undefined, view), {src: href, title: $("preview-title").textContent});
        } else if (/\.(md|txt|json|csv)$/i.test(path)) {
            const content = await request(href + "?preview=true");
            if (Array.isArray(content)) table("preview", content);
            else element("pre", content, view);
        }
        panel.scrollIntoView({block: "start"});
    });
    function draw() {
        let matches;
        if ($("step")) {
            const step = Number($("step").value);
            $("step-note").textContent = notes[project][step - 1];
            matches = paths.filter((path) => patterns[project] ? patterns[project][step - 1].test(path) :
                path.startsWith("resultats/etape" + step + "/"));
        } else {
            const pattern = $("file-search").value.toLowerCase();
            matches = paths.filter((path) => path.toLowerCase().includes(pattern));
        }
        const parent = $("files");
        parent.replaceChildren();
        if (!matches.length) element("p", "Aucun livrable pour cette sélection.", parent);
        for (const path of matches) {
            const href = "/files/" + project + "/" + path.split("/").map(encodeURIComponent).join("/");
            const row = element("div", undefined, parent);
            row.className = "file-row";
            element("span", path, row);
            if (!/\.xlsx$/i.test(path)) element("button", "Aperçu", row).onclick = () => preview(path, href);
            element("a", "Télécharger", row).href = href + "?download=true";
        }
    }
    if ($("step")) $("step").onchange = draw;
    else $("file-search").oninput = draw;
    draw();
}

run({home, dashboard, dataset, prediction, comparison, supervision, steps: library, reports: library}[page])();
