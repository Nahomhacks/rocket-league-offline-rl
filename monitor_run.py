"""Serve a local training dashboard and evaluate its final checkpoint."""

import argparse
import csv
import ctypes
import json
import math
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

from run_io import ROOT, RUNS, timestamp, write_json

ASSETS = ROOT / "dashboard"
EPISODES = 24
SEED = 71_101
MILESTONES = (1_000_000, 5_000_000, 10_000_000, 15_000_000, 20_000_000)
GROUP_LINE = re.compile(r"^(\w+)\s+(\w+)\s+W/L/T (\d+)/(\d+)/(\d+)\s+saves/threat entries (\d+)/(\d+)$")
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@lru_cache(maxsize=16)
def _cached_json(path: Path, modified: int) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_json(path: Path) -> dict:
    try:
        return _cached_json(path, path.stat().st_mtime_ns)
    except (OSError, ValueError):
        return {}


def process_running(pid: int) -> bool:
    if not pid:
        return False
    if sys.platform != "win32":
        import os

        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    kernel.WaitForSingleObject.restype = ctypes.c_uint32
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return ctypes.get_last_error() == 5  # Access denied still implies the process exists.
    try:
        return kernel.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
    finally:
        kernel.CloseHandle(handle)


def seconds_since(value: str) -> float:
    return max(0.0, time.time() - datetime.fromisoformat(value).timestamp())


def progress_rows(path: Path) -> list[dict]:
    columns = {
        "steps": "time/total_timesteps", "elapsed": "time/time_elapsed", "fps": "time/fps",
        "score": "soccar/scored_mean", "concede": "soccar/conceded_mean",
        "timeout": "soccar/timeout_mean", "touches": "soccar/touches_mean",
        "saves": "soccar/save_proxies_mean", "threats": "soccar/threat_entries_mean",
        "reward": "rollout/ep_rew_mean",
        "air": "soccar/air_start_mean", "wall": "soccar/wall_start_mean",
        "historical": "soccar/historical_play_mean",
        "reward_shift": "curriculum/reward_shift", "snapshots": "curriculum/snapshot_pool_size",
    }
    rows = []
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            for source in csv.DictReader(stream):
                point = {}
                for key, column in columns.items():
                    try:
                        number = float(source.get(column) or "nan")
                    except ValueError:
                        continue
                    if math.isfinite(number):
                        point[key] = number
                if "steps" in point and "elapsed" in point:
                    rows.append(point)
    except (OSError, csv.Error):
        pass
    return rows


def recent_rate(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    latest = rows[-1]
    recent = next((row for row in reversed(rows[:-1])
                   if latest["elapsed"] - row["elapsed"] >= 60), rows[0])
    elapsed = latest["elapsed"] - recent["elapsed"]
    return (latest["steps"] - recent["steps"]) / elapsed if elapsed else latest.get("fps", 0.0)


def checkpoints(directory: Path) -> list[tuple[int, Path]]:
    files = []
    for path in directory.glob("ppo_*.zip"):
        if path.stem[4:].isdigit() and path.is_file():
            files.append((int(path.stem[4:]), path))
    return sorted(files)


def write_run_log(directory: Path, run: dict, report_path: Path, report: dict) -> Path:
    started = datetime.fromisoformat(run["created_utc"]).astimezone()
    args, ppo = run["args"], run["ppo"]
    hours = args.get("hours")
    label = f"{hours:g}h CUDA resume" if hours else "20M CUDA"
    title = f"{hours:g}-hour Soccar 1v1 resume" if hours else "20 million step Soccar 1v1 run"
    name = f"{started.date()} - {label} - {directory.name}.md"
    path = ROOT / "Training Logs" / name
    relative = f"../runs/{directory.name}"
    focus = ("First contact, grounded attack starts, and defensive stops"
             if args.get("contact_curriculum") else "Goal-side positioning, low-shot saves, useful touches")
    completion = (f'The trainer added {run["final_steps"] - run["initial_steps"]:,} decisions and stopped after a full PPO update. '
                  if hours else f'PPO rounded the {args["steps"]:,} decision budget up to a full rollout. ')
    formatted = [
        "---", f"date: {started.date()}",
        "hyperparameters:",
        f'  - "PPO | {args["device"]} | lr {ppo["learning_rate"]}"',
        f'  - "{ppo["n_steps"]} rollout steps/arena | minibatch {ppo["batch_size"]} | {ppo["n_epochs"]} epochs"',
        f'total_instances: {args["workers"]}',
        f'reward_focus: "{focus}"',
        f'performance_notes: "{run["transitions_per_second"]:,.0f} decisions/s across the full run"',
        f'run_directory: "runs/{directory.name}"',
        f'checkpoint: "{run["checkpoint"]}"',
        f'train_seed: {args["seed"]}', f'evaluation_seed: {SEED}', "---", "",
        f"# {title}", "",
        f'Training completed at {run["final_steps"]:,} decisions after '
        f'{run["training_seconds"] / 60:.1f} minutes on {args["device"]}. '
        f'{completion}'
        f'[Run manifest]({relative}/run.json) · [Final checkpoint]({relative}/{run["checkpoint"]})',
        "", "## Held-out evaluation", "",
        f'Each row includes {EPISODES} episodes, split evenly across blue and orange, starting at seed {SEED}. '
        'Scoring and conceding end the episode. The save count is based on predicted low shots. '
        f'[Full results]({relative}/{report_path.name})',
        "",
        "| Opponent | Start | Goals for | Goals against | Timeouts | Save proxies / threat entries | Touches |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["results"]:
        formatted.append(f'| {row["opponent"]} | {row["scenario"]} | {row["scored"]} | {row["conceded"]} | '
                         f'{row["timeout"]} | {row["save_proxies"]} / {row["threat_entries"]} | {row["touches"]} |')
    scripted = [row for row in report["results"] if row["opponent"] != "frozen"]
    for label, rows in (("Scripted baselines", scripted),
                        ("Frozen comparison", [row for row in report["results"] if row["opponent"] == "frozen"])):
        if rows:
            wins, losses, timeouts = (sum(row[key] for row in rows) for key in ("scored", "conceded", "timeout"))
            formatted.extend(["", f"**{label}** · {wins} goals for, {losses} against, {timeouts} timeouts."])
    if report.get("opponent_checkpoint"):
        formatted.extend(["", f'Frozen opponent checkpoint `{Path(report["opponent_checkpoint"]).name}`.'])
    if hours:
        episodes = [episode for group in scripted for episode in group["rows"]]
        contacts = sum(episode["touches"] > 0 for episode in episodes)
        goals_with_contact = sum(episode["scored"] and episode["touches"] > 0 for episode in episodes)
        defense = [row for row in scripted if row["scenario"] == "defense"]
        conceded = sum(row["conceded"] for row in defense)
        formatted.extend([
            "", "## Ball contact and defense", "",
            f'The learner touched the ball in {contacts} of {len(episodes)} scripted episodes. '
            f'{goals_with_contact} goals came in episodes with a learner touch. '
            f'It conceded {conceded} of {sum(row["episodes"] for row in defense)} scripted defensive starts.',
            "", 'A prior learner touch does not establish who caused the goal.',
        ])
    if run.get("historical_snapshots"):
        formatted.extend([
            "", "## Training setup", "",
            f'{run["arena"]["mechanics_probability"]:.0%} of resets were assigned to air or wall practice. '
            'Self-play sampled the current policy for 80% of episodes and a frozen historical policy for 20%.',
        ])
        if schedule := run.get("reward_schedule"):
            applied = max(0.0, min(1.0, (run["final_steps"] - schedule["starts_at"])
                                    / (schedule["ends_at"] - schedule["starts_at"])))
            formatted.extend([
                "", f'The reward schedule is set to start at {schedule["starts_at"]:,} cumulative decisions '
                f'and reach its target weights at {schedule["ends_at"]:,}. '
                f'The final checkpoint reached {applied:.0%} of that range.',
            ])
    formatted.extend([
        "", "## Platinum III and Diamond testing", "",
        "Skill tier remains unmeasured. The first-goal simulator suite measures kickoff, attack, and defense "
        "against fixed opponents. To estimate a tier, use an offline game adapter and opponents with known current "
        "1v1 strength. Start with 20 full games per tier, review overcommits, kickoff losses, saves and recoveries, "
        "and record wins and goal differential. This budgets 100 minutes of regulation game clock per tier, "
        "plus setup, stoppages, overtime, and replay review. [RLBot offline framework](https://rlbot.org/)",
        "", "[[Rocket League RL]]", "",
    ])
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        draft = path.with_suffix(".md.tmp")
        draft.write_text("\n".join(formatted), encoding="utf-8")
        draft.replace(path)
    return path


class RunMonitor:
    def __init__(self, job: dict, directory: Path):
        self.job = job
        self.directory = directory
        self.eval_meta = directory / "dashboard-evaluation.json"
        self.eval_log = directory / "dashboard-evaluation.log"
        self.state = {"stage": "starting"}
        self.report_path = self.note_path = None
        self.child = None
        self.gpu = None
        self.gpu_sampled = 0.0
        self.last_rows = []

    def sample_gpu(self):
        if time.monotonic() - self.gpu_sampled < 20:
            return
        self.gpu_sampled = time.monotonic()
        try:
            raw = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                 "--format=csv,noheader,nounits"], text=True, timeout=4, creationflags=CREATE_NO_WINDOW,
            ).splitlines()[0]
            util, used, total, temperature = map(int, raw.split(","))
            self.gpu = dict(utilization=util, used=used, total=total, temperature=temperature)
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            self.gpu = None

    def start_evaluation(self, final: Path, frozen: Path | None, attempt: int) -> dict:
        with ZipFile(final) as archive:
            if archive.testzip() is not None or "policy.pth" not in archive.namelist():
                raise ValueError(f"Final checkpoint ZIP could not be verified: {final.name}")
        cmd = [sys.executable, "-u", str(ROOT / "evaluate.py"), str(final),
               "--episodes", str(EPISODES), "--seed", str(SEED), "--device", "cpu"]
        if frozen:
            cmd.extend(["--opponent-checkpoint", str(frozen)])
        with self.eval_log.open("w", encoding="utf-8") as log:
            self.child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                          creationflags=CREATE_NO_WINDOW)
        meta = dict(pid=self.child.pid, attempt=attempt, started=timestamp(), checkpoint=final.name,
                    frozen=frozen.name if frozen else None, total_groups=12 if frozen else 9)
        write_json(self.eval_meta, meta)
        return meta

    def evaluation(self, run: dict, saved: list[tuple[int, Path]]) -> tuple[str, dict, str | None]:
        final = self.directory / run["checkpoint"]
        earlier = [entry for entry in saved if entry[1] != final]
        if self.job.get("baseline_checkpoint"):
            frozen = Path(self.job["baseline_checkpoint"])
        elif run["args"].get("hours") and run.get("resume_from"):
            frozen = Path(run["resume_from"])
        else:
            frozen = min(earlier, key=lambda entry: abs(entry[0] - 10_000_000))[1] if earlier else None
        meta = read_json(self.eval_meta)
        if not meta:
            meta = self.start_evaluation(final, frozen, 1)
        lines = self.eval_log.read_text(encoding="utf-8", errors="replace").splitlines()
        groups = []
        for line in lines:
            match = GROUP_LINE.fullmatch(line)
            if match:
                opponent, scenario, *counts = match.groups()
                groups.append(dict(opponent=opponent, scenario=scenario,
                                   **dict(zip(("scored", "conceded", "timeout", "save_proxies", "threat_entries"),
                                              map(int, counts)))))
        total = meta["total_groups"]
        elapsed = seconds_since(meta["started"])
        state = dict(groups=groups, total_groups=total, episodes_per_group=EPISODES, elapsed=elapsed,
                     frozen=meta["frozen"], eta_seconds=elapsed / len(groups) * (total - len(groups)) if groups else None)
        report_name = next((Path(line.removeprefix("Evaluation: ")).name
                            for line in reversed(lines) if line.startswith("Evaluation: ")), None)
        if report_name:
            path = self.directory / report_name
            report = read_json(path)
            if report.get("model") != final.name or len(report.get("results", [])) != total:
                raise ValueError("The evaluation report did not match the final checkpoint or expected suite.")
            self.note_path = write_run_log(self.directory, run, path, report)
            self.report_path = path
            state.update(eta_seconds=0, report=path.name, note=self.note_path.name)
            return "complete", state, None
        if self.child is not None:
            alive = self.child.poll() is None
        else:
            alive = process_running(meta["pid"])
        if not alive and meta["attempt"] < 2:
            self.start_evaluation(final, frozen, 2)
            state.update(groups=[], elapsed=0, eta_seconds=None)
            return "evaluating", state, None
        if not alive:
            return "failed", state, "Evaluation stopped before writing its report. See dashboard-evaluation.log."
        return "evaluating", state, None

    def refresh(self):
        run = read_json(self.directory / "run.json")
        stage = run.get("status", "starting")
        target = self.job["steps"]
        initial = run.get("initial_steps", 0)
        hours = run.get("args", {}).get("hours")
        ppo = run.get("ppo", {})
        rollout = self.job["workers"] * ppo.get("n_steps", 512)
        rounded = initial + (target + rollout - 1) // rollout * rollout
        rows = progress_rows(self.directory / "metrics" / "progress.csv")
        if rows and (not self.last_rows or rows[-1]["steps"] >= self.last_rows[-1]["steps"]):
            self.last_rows = rows
        rows = self.last_rows
        latest = rows[-1] if rows else {}
        steps = int(run.get("final_steps", latest.get("steps", initial)))
        rate = run.get("transitions_per_second", recent_rate(rows))
        if len(rows) == 1 and hours and latest["elapsed"] > 0:
            rate = (steps - initial) / latest["elapsed"]
        saved = checkpoints(self.directory)
        error = run.get("error")
        evaluation = None
        finished = stage == "complete" and (steps >= rounded or run.get("stop_reason") == "time_limit")
        if finished and run.get("checkpoint"):
            stage, evaluation, error = self.evaluation(run, saved)
        elif stage == "complete":
            stage, error = "failed", "The trainer finished below its requested decision budget."
        elif stage in ("starting", "training") and not process_running(self.job["pid"]):
            stage, error = "failed", "The training process exited. Check its log and latest saved checkpoint."
        elif stage == "interrupted":
            error = "Training stopped before the final evaluation."
        if stage in ("starting", "training", "evaluating"):
            self.sample_gpu()
        step_seconds = max(0, rounded - steps) / rate if rate and stage == "training" else None
        deadline = run.get("deadline_utc")
        if hours and stage == "training" and deadline:
            remaining = max(0.0, datetime.fromisoformat(deadline).timestamp() - time.time())
            step_seconds = min(remaining, step_seconds) if step_seconds is not None else remaining
        start = run.get("created_utc", self.job["launched"])
        elapsed = run.get("training_seconds", seconds_since(start))
        if window_start := self.job.get("window_start_utc"):
            stop = datetime.fromisoformat(run["finished_utc"]).timestamp() if run.get("finished_utc") else time.time()
            elapsed = max(0.0, stop - datetime.fromisoformat(window_start).timestamp())
        arena = run.get("arena", {})
        summary = dict(
            stage=stage, error=error, run_id=self.directory.name, target=target, rounded=rounded,
            initial=initial, hours=hours, training_finished=finished,
            checkpoint_interval=run.get("args", {}).get("checkpoint_steps", 500_000),
            replay_available=(self.directory / "gameplay.json").is_file(),
            steps=steps, rate=rate, elapsed=elapsed,
            training_eta=step_seconds, workers=self.job["workers"], gpu=self.gpu, latest=latest,
            mechanics_probability=arena.get("mechanics_probability", 0),
            historical_probability=arena.get("historical_probability"),
            reward_schedule=run.get("reward_schedule"),
            checkpoint=saved[-1][1].name if saved else None,
            checkpoint_steps=saved[-1][0] if saved else 0, checkpoint_count=len(saved),
            history=rows[::max(1, math.ceil(len(rows) / 220))] + ([rows[-1]] if rows else []),
            evaluation=evaluation, episodes_per_group=EPISODES, milestones=MILESTONES,
            updated=timestamp(),
        )
        self.state = summary

    def watch(self):
        while True:
            try:
                self.refresh()
            except (OSError, ValueError, KeyError) as error:
                self.state = {**self.state, "error": f"Monitor read error: {error}"}
            time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--job", type=Path, default=ROOT / ".tmp" / "active-20m.json")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    directory = args.run.resolve(strict=True)
    if directory.parent != RUNS or not (directory / "run.json").is_file():
        parser.error("Use an existing run directory under this project's runs folder.")
    job = read_json(args.job.resolve(strict=True))
    # Match the launch record to this exact run. Never evaluate the newest folder by guesswork.
    with Path(job["stdout"]).open(encoding="utf-8", errors="replace") as log:
        actual = Path(log.readline().strip().removeprefix("Run: ")).resolve()
    if actual != directory:
        parser.error("This run does not match the launch record.")
    monitor = RunMonitor(job, directory)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            files = {"/": (ASSETS / "index.html", "text/html"),
                     "/gameplay": (ASSETS / "gameplay.html", "text/html"),
                     "/style.css": (ASSETS / "style.css", "text/css"),
                     "/app.js": (ASSETS / "app.js", "text/javascript"),
                     "/replay.js": (ASSETS / "replay.js", "text/javascript"),
                     "/replay.json": (directory / "gameplay.json", "application/json"),
                     "/report.json": (monitor.report_path, "application/json"),
                     "/vault-log.md": (monitor.note_path, "text/plain")}
            if path == "/api/status":
                data = json.dumps(monitor.state, allow_nan=False).encode("utf-8")
                content_type = "application/json"
            elif path in files and files[path][0] is not None and files[path][0].is_file():
                file, content_type = files[path]
                data = file.read_bytes()
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        threading.Thread(target=monitor.watch, daemon=True).start()
        print(f"Training dashboard: http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
