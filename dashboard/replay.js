"use strict";

const el = id => document.getElementById(id);
const set = (id, text) => { el(id).textContent = text; };
const canvas = el("pitch");
const ctx = canvas.getContext("2d");
const backdrop = document.createElement("canvas");
backdrop.width = canvas.width;
backdrop.height = canvas.height;
const bg = backdrop.getContext("2d");
const colors = ["#68b1ff", "#ff9d54"];
const center = [canvas.width / 2, canvas.height / 2];
let data, clip, duration, scale;
let time = 0;
let playing = false;
let lastTimestamp;
let animation;

const point = (x, y, z = 0) => [center[0] + y * scale, center[1] - x * scale - z * scale * .36];
const lerp = (from, to, t) => from + (to - from) * t;
const seconds = value => value.toFixed(1) + "s";
const disc = (context, position, radius, fill) => {
  context.beginPath();
  context.arc(...position, radius, 0, Math.PI * 2);
  context.fillStyle = fill;
  context.fill();
};

function drawBackdrop(field) {
  const {width, length, net, goal} = field;
  scale = Math.min((canvas.width - 105) / (2 * net), (canvas.height - 72) / (2 * width));
  const background = bg.createLinearGradient(0, 0, canvas.width, canvas.height);
  background.addColorStop(0, "#0c1726");
  background.addColorStop(1, "#171b23");
  bg.fillStyle = background;
  bg.fillRect(0, 0, canvas.width, canvas.height);
  for (let team = 0; team < 2; team++) {
    const side = team === 0 ? -1 : 1;
    const [left, top] = point(goal, side === -1 ? -net : length);
    bg.fillStyle = team === 0 ? "#193f6b" : "#663819";
    bg.strokeStyle = colors[team];
    bg.lineWidth = 2.5;
    bg.fillRect(left, top, (net - length) * scale, 2 * goal * scale);
    bg.strokeRect(left, top, (net - length) * scale, 2 * goal * scale);
    bg.fillStyle = "#ffffff32";
    for (let i = 1; i < 7; i++) bg.fillRect(left, top + i * goal * scale / 3.5, (net - length) * scale, 1);
  }
  const [left, top] = point(width, -length);
  const w = 2 * length * scale, h = 2 * width * scale;
  bg.save();
  bg.beginPath();
  bg.roundRect(left, top, w, h, 46);
  bg.clip();
  const turf = bg.createLinearGradient(left, top, left + w, top);
  turf.addColorStop(0, "#173951");
  turf.addColorStop(.5, "#163c3b");
  turf.addColorStop(1, "#4b3b2a");
  bg.fillStyle = turf;
  bg.fillRect(left, top, w, h);
  for (let i = 0; i < 10; i += 2) {
    bg.fillStyle = "#ffffff09";
    bg.fillRect(left + i * w / 10, top, w / 10, h);
  }
  bg.strokeStyle = "#a6ccd470";
  bg.lineWidth = 2;
  bg.beginPath();
  bg.moveTo(center[0], top);
  bg.lineTo(center[0], top + h);
  bg.stroke();
  bg.beginPath();
  bg.arc(...center, 915 * scale, 0, Math.PI * 2);
  bg.stroke();
  disc(bg, center, 3, "#a6ccd4");
  bg.strokeRect(left, center[1] - 1480 * scale, 1220 * scale, 2960 * scale);
  bg.strokeRect(left + w - 1220 * scale, center[1] - 1480 * scale, 1220 * scale, 2960 * scale);
  bg.restore();
  bg.beginPath();
  bg.roundRect(left, top, w, h, 46);
  bg.strokeStyle = "#9ab8cc";
  bg.lineWidth = 2.5;
  bg.stroke();
}

function drawCar(ctx, frame, next, t, team) {
  if (frame[6]) return;
  const xyz = frame.slice(0, 3).map((value, i) => lerp(value, next[i], t));
  const fx = lerp(frame[3], next[3], t);
  const fy = lerp(frame[4], next[4], t);
  const location = point(...xyz);
  disc(ctx, point(xyz[0], xyz[1]), 9, "#00000055");
  ctx.save();
  ctx.translate(...location);
  ctx.rotate(Math.atan2(-fx, fy));
  ctx.fillStyle = colors[team];
  ctx.beginPath();
  ctx.moveTo(14, 0);
  ctx.lineTo(6, -7);
  ctx.lineTo(-11, -7);
  ctx.lineTo(-13, -4);
  ctx.lineTo(-13, 4);
  ctx.lineTo(-11, 7);
  ctx.lineTo(6, 7);
  ctx.closePath();
  ctx.fill();
  if (team === clip.team) {
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  ctx.fillStyle = "#111b2d";
  ctx.fillRect(-5, -4, 9, 8);
  ctx.restore();
  ctx.font = "700 13px system-ui";
  ctx.textAlign = "center";
  const learner = team === clip.team;
  ctx.fillStyle = learner ? "#ffffff" : "#e1b7a0";
  ctx.fillText(learner ? "LEARNER" : "RIVAL", location[0], location[1] + (learner ? -16 : 25));
}

function drawPitch(ctx, episode) {
  const end = (episode.frames.length - 1) * data.dt;
  const playTime = Math.min(time, end);
  const i = Math.min(Math.floor(playTime / data.dt + 1e-7), episode.frames.length - 1);
  const t = Math.max(0, Math.min(1, playTime / data.dt - i));
  const frame = episode.frames[i], next = episode.frames[Math.min(i + 1, episode.frames.length - 1)];
  const ball = frame.ball.map((value, index) => lerp(value, next.ball[index], t));
  ctx.drawImage(backdrop, 0, 0);
  for (const [index, pad] of data.field.pads.entries()) {
    disc(ctx, point(...pad.slice(0, 2)), pad[2] > 71 ? 4 : 2.6,
      frame.pads[index] === "1" ? "#f8cf78a8" : "#1423236f");
  }
  for (let j = Math.max(0, i - 14); j < i; j += 2) {
    const previous = episode.frames[j].ball;
    disc(ctx, point(...previous), 2.3, "rgba(240,247,255," + (.5 * (1 - (i - j) / 15)) + ")");
  }
  drawCar(ctx, frame.cars[0], next.cars[0], t, 0);
  drawCar(ctx, frame.cars[1], next.cars[1], t, 1);
  const ballPoint = point(...ball);
  disc(ctx, point(ball[0], ball[1]), 8, "#03091080");
  disc(ctx, ballPoint, Math.max(6, data.field.radius * scale), "#f8faff");
  disc(ctx, [ballPoint[0] + 2, ballPoint[1] + 2], 2, "#8aa1b8");
  const ended = time >= end;
  const outcome = episode.outcome;
  const result = ended
    ? outcome.scored ? "Learner’s team scored" : outcome.conceded ? "Learner conceded" : "Time limit"
    : "In play";
  return {frame, ended, outcome, result};
}

function draw() {
  if (!clip) return;
  const {frame, ended, outcome, result} = drawPitch(ctx, clip.after ?? clip);
  if (clip.before) {
    const previous = drawPitch(el("pitch-before").getContext("2d"), clip.before);
    set("before-status", previous.result + " · " + previous.frame.touches + " learner touches");
    set("after-status", result + " · " + frame.touches + " learner touches");
  }
  const scoringTeam = outcome.scored ? clip.team : 1 - clip.team;
  set("blue-score", ended && !outcome.timeout && scoringTeam === 0 ? "1" : "0");
  set("orange-score", ended && !outcome.timeout && scoringTeam === 1 ? "1" : "0");
  set("game-clock", seconds(time));
  set("play-time", seconds(time) + " / " + seconds(duration));
  set("replay-touches", frame.touches);
  set("replay-boost", Math.round(frame.cars[clip.team][5]) + "%");
  set("replay-result", result);
  el("seek").value = time;
}

function updateTransport() {
  set("play", playing ? "Pause" : time >= duration ? "Replay" : "Play");
  set("replay-state", playing ? "Playing" : time >= duration ? "Episode ended" : time > 0 ? "Paused" : "Ready to play");
}

function selectClip() {
  cancelAnimationFrame(animation);
  clip = data.clips[Number(el("clip").value)];
  const after = clip.after ?? clip;
  duration = (Math.max(after.frames.length, clip.before?.frames.length ?? 0) - 1) * data.dt;
  time = 0;
  playing = false;
  el("seek").max = duration;
  set("blue-label", clip.team === 0 ? "BLUE · LEARNER" : "BLUE · RIVAL");
  set("orange-label", clip.team === 1 ? "ORANGE · LEARNER" : "ORANGE · RIVAL");
  set("episode-meta", "Opponent: " + clip.opponent + " · seed " + clip.seed);
  updateTransport();
  draw();
}

function animate(timestamp) {
  if (!playing) return;
  if (lastTimestamp !== undefined) {
    time = Math.min(duration, time + (timestamp - lastTimestamp) / 1000 * Number(el("speed").value));
    draw();
  }
  lastTimestamp = timestamp;
  if (time < duration) animation = requestAnimationFrame(animate);
  else {
    playing = false;
    updateTransport();
  }
}

el("play").addEventListener("click", () => {
  playing = !playing;
  if (playing) {
    if (time >= duration) time = 0;
    lastTimestamp = undefined;
    animation = requestAnimationFrame(animate);
  } else cancelAnimationFrame(animation);
  updateTransport();
  draw();
});
el("seek").addEventListener("input", event => {
  time = Number(event.target.value);
  if (time >= duration) {
    playing = false;
    cancelAnimationFrame(animation);
  }
  updateTransport();
  draw();
});
el("clip").addEventListener("change", selectClip);
window.addEventListener("blur", () => { lastTimestamp = undefined; });

function showComparison(replay) {
  el("replay-pitches").classList.add("comparison");
  for (const id of ["before-panel", "after-title", "after-status", "paired-evidence"]) el(id).hidden = false;
  const label = (name, file) => name + " · " + Number(file.match(/\d+/)[0]).toLocaleString() + " steps";
  set("before-title", label("BEFORE", replay.before_checkpoint));
  set("after-title", label("FINAL", replay.checkpoint));
  set("replay-description", "The checkpoints share the same starting positions, opponent, and playback clock.");
  set("paired-description", replay.comparison[0].before.episodes + " matched episodes per scenario for each checkpoint.");
  for (const group of replay.comparison) {
    const row = document.createElement("tr");
    const keys = ["contacted", "elevated_contact", "wall_contact", "contact_goals", "conceded"];
    for (const value of [group.scenario, ...keys.map(key => group.before[key] + " → " + group.after[key])]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    el("paired-results").append(row);
  }
}

async function loadReplay() {
  try {
    const response = await fetch("/replay.json", {cache: "no-store"});
    if (response.status === 404) {
      const status = await fetch("/api/status", {cache: "no-store"});
      if (status.ok) {
        const run = await status.json();
        if (run.hours && ["training", "evaluating", "complete"].includes(run.stage)) {
          set("replay-state", "Waiting for final replay");
          set("replay-description", "The paired replay will appear here once training and the comparison are finished.");
          window.setTimeout(loadReplay, 30_000);
          return;
        }
      }
    }
    if (!response.ok) throw new Error("Replay could not be loaded.");
    data = await response.json();
    drawBackdrop(data.field);
    if (data.comparison) showComparison(data);
    for (const [index, episode] of data.clips.entries()) {
      el("clip").append(new Option(episode.title, index));
    }
    el("play").disabled = false;
    el("seek").disabled = false;
    selectClip();
  } catch (error) {
    el("replay-error").hidden = false;
    set("replay-error", error.message);
    set("replay-state", "Replay unavailable");
  }
}

loadReplay();
