"use strict";

const el = id => document.getElementById(id);
const set = (id, text) => { el(id).textContent = text; };
const number = value => Number.isFinite(value) ? value.toLocaleString(undefined, {maximumFractionDigits: 0}) : "—";
const decimal = value => Number.isFinite(value) ? value.toFixed(2) : "—";
const percent = value => Number.isFinite(value) ? (value * 100).toFixed(1) + "%" : "—";
let current;
let shownRows = [];
let axisStart = 0;
let axisEnd = 1;
let evidenceLoaded = false;

function duration(value) {
  if (!Number.isFinite(value)) return "—";
  const seconds = Math.max(0, Math.round(value));
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor(seconds / 60) % 60;
  if (hours) return hours + "h " + minutes + "m";
  if (minutes) return minutes + "m " + seconds % 60 + "s";
  return seconds + "s";
}

function wallClock(seconds, now) {
  const clock = new Date(now + seconds * 1000);
  return new Intl.DateTimeFormat(undefined, {hour: "numeric", minute: "2-digit", timeZoneName: "short"}).format(clock);
}

function svg(tag, attrs, content) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (content !== undefined) node.textContent = content;
  return node;
}

function chartDetail(row) {
  if (!row) return;
  set("chart-detail", number(row.steps) + " steps · scored " + percent(row.score)
    + " · conceded " + percent(row.concede) + " · timed out " + percent(row.timeout));
}

function drawChart(data) {
  const end = Math.max(data.steps, 1);
  const initial = Math.min(data.initial ?? 0, end - 1);
  axisStart = el("range").value === "recent" ? Math.max(initial, end - 5_000_000) : initial;
  axisEnd = end;
  shownRows = data.history.filter(row => row.steps >= axisStart && Number.isFinite(row.score));
  const x = steps => 48 + (steps - axisStart) / (axisEnd - axisStart) * 574;
  const y = rate => 14 + 187 * (1 - Math.min(1, Math.max(0, rate)));
  const chart = el("chart");
  chart.replaceChildren();
  for (let i = 0; i <= 4; i++) {
    const height = y(i / 4);
    chart.append(svg("line", {x1: 48, x2: 622, y1: height, y2: height, class: "grid-line"}),
                 svg("text", {x: 42, y: height + 4, "text-anchor": "end", class: "axis"}, i * 25 + "%"));
    const steps = axisStart + (axisEnd - axisStart) * i / 4;
    const label = steps === 0 ? "0" : steps < 1_000_000 ? Math.round(steps / 1000) + "k"
      : (steps / 1_000_000).toFixed(1) + "M";
    chart.append(svg("text", {x: x(steps), y: 223, "text-anchor": i === 4 ? "end" : "middle", class: "axis"}, label));
  }
  for (const key of ["score", "concede", "timeout"]) {
    const points = shownRows.filter(row => Number.isFinite(row[key]))
      .map(row => x(row.steps).toFixed(1) + "," + y(row[key]).toFixed(1)).join(" ");
    if (points) chart.append(svg("polyline", {points, class: "trace " + key}));
  }
  if (shownRows.length) chartDetail(shownRows.at(-1));
}

el("chart").addEventListener("pointermove", event => {
  if (!shownRows.length) return;
  const box = el("chart").getBoundingClientRect();
  const ratio = Math.min(1, Math.max(0, ((event.clientX - box.left) / box.width * 640 - 48) / 574));
  const step = axisStart + ratio * (axisEnd - axisStart);
  let closest = shownRows[0];
  for (const row of shownRows) {
    if (Math.abs(row.steps - step) < Math.abs(closest.steps - step)) closest = row;
  }
  chartDetail(closest);
});
el("chart").addEventListener("pointerleave", () => chartDetail(shownRows.at(-1)));
el("range").addEventListener("change", () => { if (current) drawChart(current); });

function renderTimeline(data) {
  const initial = data.initial ?? 0;
  const timed = Boolean(data.hours);
  const entries = [
    [data.checkpoint_count ? "First checkpoint saved" : "First checkpoint",
      data.checkpoint_count > 0, "Available for simulator testing",
      (initial + (data.checkpoint_interval ?? 500_000) - data.steps) / data.rate],
  ];
  if (timed) {
    const total = data.hours * 3600;
    for (const fraction of [.25, .5, .75]) {
      entries.push([Math.round(fraction * 100) + "% of training window",
        data.elapsed >= total * fraction, "Milestone reached", total * fraction - data.elapsed]);
    }
    entries.push(["Final checkpoint", data.training_finished, "Final checkpoint saved", data.training_eta]);
  } else {
    for (const step of data.milestones) {
      const final = step === data.target;
      entries.push([number(step / 1_000_000) + "M " + (final ? "final checkpoint" : "decisions"),
        final ? data.checkpoint_steps >= data.rounded : data.steps >= step,
        final ? "Final checkpoint saved" : "Milestone reached",
        ((final ? data.rounded : step) - data.steps) / data.rate]);
    }
  }
  const items = entries.map(([title, done, label, remaining]) => {
    const li = document.createElement("li");
    if (done) li.classList.add("done");
    const name = document.createElement("strong");
    name.textContent = title;
    const timing = document.createElement("span");
    const estimate = data.stage === "training" && Number.isFinite(remaining) ? duration(remaining) : "Queued";
    timing.textContent = done ? label : estimate;
    li.append(name, timing);
    return li;
  });
  el("milestones").replaceChildren(...items);
}

function renderEvaluation(data) {
  const evaluation = data.evaluation;
  const groups = evaluation?.groups || [];
  const total = evaluation?.total_groups ?? 12;
  el("eval-bar").max = total;
  el("eval-bar").value = groups.length;
  set("groups", groups.length + " / " + total + " groups");
  if (evaluation?.frozen) {
    set("eval-plan", "Final policy vs. three scripted opponents and " + evaluation.frozen
      + ". Each pairing tests kickoff, attack, and defense with 24 episodes split evenly across sides.");
  } else if (data.hours) set("eval-plan", "After training, the final policy plays the original 20M checkpoint and three scripted opponents on the same held-out starts.");
  const complete = data.stage === "complete";
  const evaluating = data.stage === "evaluating";
  set("eval-status", complete ? "Results logged" : evaluating ? "Running" : data.stage === "failed" ? "Needs attention" : "Queued");
  set("eval-eta", complete ? number(total * data.episodes_per_group) + " episodes finished"
    : evaluating ? (evaluation.eta_seconds === null ? "Measuring the first group" : "About " + duration(evaluation.eta_seconds) + " left")
      : "Starts after the final save");
  set("candidate-time", complete ? "Evaluation complete · results ready"
    : evaluating ? "Evaluation running"
      : Number.isFinite(data.training_eta) ? "Final checkpoint in about " + duration(data.training_eta) : "After training");
  el("results-wrap").hidden = !groups.length;
  el("report-links").hidden = !evaluation?.report;
  const rows = groups.map(group => {
    const tr = document.createElement("tr");
    for (const value of [group.opponent, group.scenario, group.scored, group.conceded,
      group.timeout, group.save_proxies + " / " + group.threat_entries]) {
      const td = document.createElement("td");
      td.textContent = value;
      tr.append(td);
    }
    return tr;
  });
  el("results").replaceChildren(...rows);
}

async function showEvidence() {
  if (evidenceLoaded) return;
  try {
    const response = await fetch("/report.json", {cache: "no-store", signal: AbortSignal.timeout(6000)});
    if (!response.ok) return;
    const report = await response.json();
    const rows = report.results.flatMap(group => group.rows);
    const scripted = report.results.filter(group => group.opponent !== "frozen");
    const defense = scripted.filter(group => group.scenario === "defense");
    const goals = rows.filter(row => row.scored);
    const noTouchGoals = goals.filter(row => row.touches === 0).length;
    const sum = (groups, key) => groups.reduce((total, group) => total + group[key], 0);
    set("evidence-outcome", "Scripted opponents · " + sum(scripted, "scored") + " goals for · "
      + sum(scripted, "conceded") + " against · " + sum(scripted, "timeout") + " timeouts");
    set("evidence-touches", noTouchGoals + " of " + goals.length
      + " goals across the suite occurred without a learner touch. Attack drills can roll into the net on their own.");
    set("evidence-defense", "The policy conceded on " + sum(defense, "conceded") + " of "
      + sum(defense, "episodes") + " scripted defensive starts. Ball contact and defensive conversion are the next simulator checks.");
    el("evidence").hidden = false;
    evidenceLoaded = true;
  } catch {
    // The next dashboard poll can retry if the report is briefly unavailable.
  }
}

function render(data) {
  const now = Date.parse(data.updated);
  const stages = {starting: "Starting", training: "Training live", evaluating: "Evaluating", complete: "Completed",
    interrupted: "Interrupted", failed: "Needs attention"};
  const timed = Boolean(data.hours);
  const finalSaved = data.training_finished ?? data.checkpoint_steps >= data.rounded;
  const progress = finalSaved ? 1 : timed ? Math.min(.999, data.elapsed / (data.hours * 3600))
    : Math.min(1, data.steps / data.rounded);
  const fresh = Date.now() - now < 15_000;
  set("connection", fresh ? "● Connected" : "◌ Waiting for data");
  el("connection").classList.toggle("live", fresh);
  set("stage", stages[data.stage] ?? data.stage);
  el("stage").classList.toggle("problem", Boolean(data.error));
  el("notice").hidden = !data.error;
  set("notice", data.error || "");
  set("run-id", data.run_id);
  if (timed) set("title", data.hours + "-hour training resume");
  set("percent", (progress * 100).toFixed(1) + "%");
  el("training-bar").value = progress * 100;
  const stepLabel = timed ? number(data.steps) + " total decisions · " + number(data.steps - data.initial) + " added"
    : number(data.steps) + " / " + number(data.rounded) + " learner decisions";
  set("step-label", stepLabel);
  el("gameplay-nav").hidden = data.replay_available === false;
  el("gameplay-report").hidden = data.replay_available === false;
  set("eta", finalSaved ? "Finished" : data.steps >= data.rounded ? "Saving" : duration(data.training_eta));
  set("finish", finalSaved ? "Full rollout saved" : Number.isFinite(data.training_eta)
    ? "Around " + wallClock(data.training_eta, now) : "Based on recent speed");
  set("rate", number(data.rate));
  set("elapsed", duration(data.elapsed));
  set("workers", data.workers + " simulator workers");
  set("save-step", data.checkpoint_steps ? number(data.checkpoint_steps) : "—");
  set("save-count", data.checkpoint_count ? data.checkpoint_count + " checkpoints saved" : "Waiting for the first checkpoint");
  set("touches", decimal(data.latest.touches));
  set("saves", decimal(data.latest.saves));
  set("reward", decimal(data.latest.reward));
  el("curriculum").hidden = !(data.mechanics_probability || Number.isFinite(data.historical_probability) || data.reward_schedule);
  const mechanics = (data.latest.air ?? 0) + (data.latest.wall ?? 0);
  set("mechanics", data.mechanics_probability ? percent(data.mechanics_probability) + " air or wall starts planned"
    + (Number.isFinite(data.latest.air) ? " · " + percent(mechanics) + " in recent episodes" : "") : "");
  const historical = data.historical_probability;
  set("self-play", Number.isFinite(historical) ? percent(1 - historical) + " current · " + percent(historical) + " historical"
    + (data.latest.snapshots ? " · " + number(data.latest.snapshots) + " snapshots" : "") : "");
  const schedule = data.reward_schedule;
  set("reward-shift", schedule ? "Reward shift " + number(schedule.starts_at / 1_000_000) + "M–"
    + number(schedule.ends_at / 1_000_000) + "M · " + percent(data.latest.reward_shift ?? 0) + " applied" : "");
  if (data.gpu) set("gpu", data.gpu.utilization + "% activity · " + (data.gpu.used / 1024).toFixed(1)
    + " / " + (data.gpu.total / 1024).toFixed(1) + " GiB · " + data.gpu.temperature + "°C");
  set("updated", "UPDATED " + wallClock(0, now));
  renderTimeline(data);
  drawChart(data);
  renderEvaluation(data);
}

async function refresh() {
  try {
    const response = await fetch("/api/status", {cache: "no-store", signal: AbortSignal.timeout(6000)});
    if (!response.ok) throw new Error("Dashboard unavailable");
    const data = await response.json();
    if (!data.updated) return;
    current = data;
    render(data);
    if (data.evaluation?.report) await showEvidence();
  } catch {
    set("connection", "◌ Reconnecting…");
    el("connection").classList.remove("live");
  } finally {
    window.setTimeout(refresh, 4000);
  }
}

refresh();
