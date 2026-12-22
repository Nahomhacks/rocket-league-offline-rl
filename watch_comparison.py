"""Wait for the timed trainer's final save, then build the checkpoint comparison."""

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from monitor_run import CREATE_NO_WINDOW, process_running, read_json
from run_io import ROOT, RUNS, timestamp, write_json


def write_comparison_note(directory, report):
    date = datetime.now().astimezone().date()
    note = ROOT / "Training Logs" / f"{date} - Checkpoint gameplay comparison - {directory.name}.md"
    title = "Wall, aerial, and kickoff checkpoint comparison"
    lines = [
        f"# {title}", "",
        f'The baseline was `{report["before"]}`. The final checkpoint was `{report["after"]}`.',
        f'Each checkpoint played {report["episodes"]} matched starts per scenario against the same scripted '
        'pressure opponent. Half of the starts used each team. The replay uses the first seed in each group.',
        "", "[Watch the paired replay](http://127.0.0.1:8766/gameplay) · "
        f"[Episode data](../runs/{directory.name}/comparison.json)", "",
        "| Scenario | Checkpoint | Contact episodes | Elevated contact episodes | Wall contact episodes | Goals with contact | Conceded | Timeouts |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in report["results"]:
        for label in ("before", "after"):
            row = result[label]
            lines.append(f'| {result["scenario"]} | {label} | {row["contacted"]} | {row["elevated_contact"]} | '
                         f'{row["wall_contact"]} | {row["contact_goals"]} | {row["conceded"]} | {row["timeout"]} |')
    lines.extend([
        "", "Elevated contact uses ball and car height at the decision that registered a touch. Wall contact uses ball "
        "height and distance from the sidewall. These measures are proxies for mechanics. A goal in a contact episode "
        "can still be an own goal by the opponent.",
        "", "Wall starts, self-play, reward changes, and additional training time belong to the same run. "
        "This comparison measures their combined outcome.", "",
    ])
    note.parent.mkdir(parents=True, exist_ok=True)
    draft = note.with_suffix(".md.tmp")
    draft.write_text("\n".join(lines), encoding="utf-8")
    draft.replace(note)
    return note


def watch(directory, job):
    status = directory / "comparison-status.json"
    last_save = None
    missing_process_checks = 0

    def report(stage, **details):
        write_json(status, dict(stage=stage, checked=timestamp(), run=directory.name, **details))

    while True:
        run = read_json(directory / "run.json")
        if run.get("status") == "complete":
            break
        if run.get("status") in ("failed", "interrupted"):
            report("training_stopped", reason=run.get("error") or run.get("stop_reason"))
            return 1
        missing_process_checks = 0 if process_running(job["pid"]) else missing_process_checks + 1
        if missing_process_checks >= 2:
            report("training_stopped", reason="The trainer exited before publishing a complete run manifest.")
            return 1
        saves = sorted(directory.glob("ppo_*.zip"))
        newest = saves[-1].name if saves else None
        if newest != last_save or not status.exists():
            report("watching", checkpoint=newest, deadline=run.get("deadline_utc"))
            last_save = newest
        time.sleep(30)

    final_name = run["checkpoint"]
    before = Path(run["resume_from"])
    final = directory / final_name
    existing_report = read_json(directory / "comparison.json")
    existing_replay = read_json(directory / "gameplay.json")
    if (existing_report.get("after"), existing_replay.get("checkpoint")) != (final_name, final_name):
        cmd = [sys.executable, "-u", str(ROOT / "compare_gameplay.py"), str(before), str(final), str(directory)]
        for attempt in (1, 2):
            report("comparing", checkpoint=final_name, attempt=attempt)
            try:
                completed = subprocess.run(cmd, cwd=ROOT, timeout=1200, creationflags=CREATE_NO_WINDOW)
                if completed.returncode == 0:
                    break
            except subprocess.TimeoutExpired:
                pass
        else:
            report("comparison_failed", checkpoint=final_name)
            return 1
    result = read_json(directory / "comparison.json")
    replay = read_json(directory / "gameplay.json")
    if (result.get("before") != before.name or result.get("after") != final_name
            or replay.get("checkpoint") != final_name or len(replay.get("clips", [])) != 3):
        report("comparison_failed", checkpoint=final_name, reason="Output did not match the final save.")
        return 1
    note = write_comparison_note(directory, result)
    report("complete", checkpoint=final_name, note=str(note), replay=str(directory / "gameplay.json"))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    directory = args.run.resolve(strict=True)
    job = read_json(args.job)
    with Path(job["stdout"]).open(encoding="utf-8", errors="replace") as log:
        launched = Path(log.readline().strip().removeprefix("Run: ")).resolve()
    if directory.parent != RUNS or launched != directory:
        parser.error("The training directory must match the launch record.")
    raise SystemExit(watch(directory, job))
