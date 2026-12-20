"""Run SB3 PPO in a parent process and one RocketSim arena per spawn worker."""

import argparse
import json
import multiprocessing as mp
import os
import platform
import shutil
import signal
import sys
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from time import perf_counter

from run_io import load_contract, new_run, publish_checkpoint, timestamp, write_json


def args_from_cli():
    p = argparse.ArgumentParser(description=__doc__)
    threads = os.cpu_count() or 2
    p.add_argument("--workers", type=int, default=min(32, max(2, threads - threads % 2)))
    p.add_argument("--steps", type=int, default=20_000_000, help="Additional agent transitions; rounds up to a rollout.")
    p.add_argument("--hours", type=float, help="Stop after this many training hours or at the step cap.")
    p.add_argument("--until-stopped", action="store_true", help="Continue until a stop signal instead of using the step cap.")
    p.add_argument("--save-at-utc", help="Extra checkpoint milestone at this timezone-aware ISO timestamp; training continues.")
    p.add_argument("--coaching-baseline", help="After a normal stop, compare the final model with this baseline on held-out drills.")
    p.add_argument("--deadline-utc", help="Also stop at this timezone-aware ISO timestamp.")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-steps", type=int, default=512, help="Transitions per arena per PPO rollout.")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--action-repeat", type=int, default=8)
    p.add_argument("--drill-probability", type=float, default=0.35)
    p.add_argument("--contact-curriculum", action="store_true",
                   help="Start attack drills with a stationary ball and reward the first learner touch.")
    p.add_argument("--mechanics-probability", type=float, default=0.0, help="Fraction of air and wall starts combined.")
    p.add_argument("--scenario-weights", type=float, nargs=6, metavar="W",
                   help="Override start mix: kickoff attack defense air wall recovery. Nonnegative relative weights.")
    p.add_argument("--reward-anneal-from", type=int, help="Lifetime step count where the reward shift begins.")
    p.add_argument("--reward-anneal-steps", type=int, default=20_000_000)
    p.add_argument("--opponent", choices=("mixed", "chase", "pressure", "shadow"), default="mixed")
    p.add_argument("--opponent-checkpoint", help="Use a frozen checkpoint for a fraction of training episodes.")
    p.add_argument("--frozen-probability", type=float, default=0.40)
    p.add_argument("--self-play-snapshot", action="append", default=[], help="Seed the 20%% historical pool. Repeat for more.")
    p.add_argument("--opponent-snapshot-steps", type=int, default=20_000_000)
    p.add_argument("--resume", help="Run folder, latest.json, or checkpoint ZIP from this project.")
    p.add_argument("--checkpoint-steps", type=int, default=500_000)
    p.add_argument("--checkpoint-minutes", type=float, default=15.0)
    p.add_argument("--learner-threads", type=int, default=4)
    p.add_argument("--keep-awake", action="store_true", help="Prevent Windows automatic sleep during this run; restore on exit.")
    a = p.parse_args()
    if a.until_stopped and (a.hours is not None or a.deadline_utc):
        p.error("--until-stopped cannot be combined with a time limit.")
    if a.save_at_utc:
        try:
            milestone = datetime.fromisoformat(a.save_at_utc)
        except ValueError:
            p.error("--save-at-utc must be an ISO timestamp with a timezone.")
        if milestone.utcoffset() is None:
            p.error("--save-at-utc must include a timezone.")
    if a.hours is not None and not 0 < a.hours <= 168:
        p.error("--hours must be greater than zero and at most 168.")
    if a.deadline_utc:
        try:
            deadline = datetime.fromisoformat(a.deadline_utc)
        except ValueError:
            p.error("--deadline-utc must be an ISO timestamp with a timezone.")
        if a.hours is None or deadline.utcoffset() is None or deadline <= datetime.now(timezone.utc):
            p.error("--deadline-utc requires --hours and a future timestamp with a timezone.")
    if min(a.workers, a.steps, a.epochs, a.n_steps, a.checkpoint_steps, a.learner_threads) < 1:
        p.error("Workers, steps, rollout length, epochs, checkpoint steps, and learner threads must be positive.")
    if a.batch_size < 2 or a.workers * a.n_steps % a.batch_size != 0:
        p.error("--batch-size must be at least 2 and divide --workers × --n-steps.")
    if not (1 <= a.action_repeat <= 16 and 0 <= a.seed < 2**32 - a.workers):
        p.error("Action repeat must be 1..16 and all worker seeds must fit in uint32.")
    if not (0 < a.gamma < 1 and 0 < a.learning_rate <= 1 and 0 < a.checkpoint_minutes < float("inf")):
        p.error("Invalid gamma, learning rate, or checkpoint minutes.")
    if not (0 <= a.drill_probability <= 1 and 0 <= a.frozen_probability <= 1 and 0 <= a.mechanics_probability <= 1):
        p.error("Probabilities must be in [0, 1].")
    if a.opponent_checkpoint and a.self_play_snapshot:
        p.error("Choose either a fixed frozen opponent or a self-play pool.")
    if a.opponent_snapshot_steps < 1 or a.reward_anneal_steps < 1:
        p.error("Snapshot interval and reward transition length must be positive.")
    if a.reward_anneal_from is not None and a.reward_anneal_from < 0:
        p.error("Reward transition must begin at a non-negative lifetime step.")
    if a.scenario_weights is not None:
        import math
        if any(not math.isfinite(w) or w < 0 for w in a.scenario_weights) or sum(a.scenario_weights) <= 0:
            p.error("Scenario weights must be finite, nonnegative, and have positive sum.")
    return a


class StopAtBoundary(Exception):
    """The next rollout has not started; the optimizer state is consistent."""


def main() -> int:
    a = args_from_cli()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure

    from arena import ArenaConfig, METRICS, POLICY_SCHEMA
    from reward import MECHANICS_WEIGHTS, RewardWeights
    from vector_env import ArenaVecEnv

    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable. Check nvidia-smi and the CUDA wheel, or use --device cpu.")
    torch.set_num_threads(a.learner_threads)
    torch.set_num_interop_threads(1)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    resume = rival = None
    baseline = None
    if a.resume:
        resume, _ = load_contract(a.resume, POLICY_SCHEMA, a.action_repeat)
    if a.opponent_checkpoint:
        rival, _ = load_contract(a.opponent_checkpoint, POLICY_SCHEMA, a.action_repeat)
    if a.coaching_baseline:
        if a.action_repeat != 8:
            raise ValueError("Coaching evaluation requires action repeat 8.")
        baseline, _ = load_contract(a.coaching_baseline, POLICY_SCHEMA, a.action_repeat)
    snapshot_paths = list(dict.fromkeys(load_contract(path, POLICY_SCHEMA, a.action_repeat)[0]
                                       for path in a.self_play_snapshot))
    arena = ArenaConfig(action_repeat=a.action_repeat, gamma=a.gamma, drill_probability=a.drill_probability,
                        opponent=a.opponent, opponent_checkpoint=str(rival) if rival else None,
                        frozen_probability=a.frozen_probability, contact_curriculum=a.contact_curriculum,
                        mechanics_probability=a.mechanics_probability,
                        historical_probability=0.2 if snapshot_paths else None,
                        scenario_weights=tuple(a.scenario_weights) if a.scenario_weights is not None else None)
    ppo = dict(n_steps=a.n_steps, batch_size=a.batch_size, n_epochs=a.epochs,
               learning_rate=a.learning_rate, gamma=a.gamma, gae_lambda=0.97,
               clip_range=0.2, ent_coef=0.012, vf_coef=0.5, max_grad_norm=0.5,
               target_kl=0.03)
    directory = new_run()
    manifest_path = directory / "run.json"
    manifest = dict(status="starting", created_utc=timestamp(), policy_schema=POLICY_SCHEMA,
                    args=vars(a), arena=asdict(arena), ppo=ppo, network=[256, 256],
                    reward=asdict(RewardWeights()), resume_from=str(resume) if resume else None,
                    reward_schedule=None if a.reward_anneal_from is None else {
                        "starts_at": a.reward_anneal_from,
                        "ends_at": a.reward_anneal_from + a.reward_anneal_steps,
                        "targets": MECHANICS_WEIGHTS,
                    },
                    historical_snapshots=[str(path) for path in snapshot_paths],
                    system=dict(python=platform.python_version(), threads=os.cpu_count(),
                                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if a.device == "cuda" else None),
                    packages={p: version(p) for p in ("torch", "stable-baselines3", "rlgym",
                                                     "rlgym-rocket-league", "rocketsim", "gymnasium", "numpy")})
    write_json(manifest_path, manifest)
    print(f"Run: {directory}\nStarting {a.workers} RocketSim workers; learner={a.device}", flush=True)

    stop_requested = False

    def stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signals = [signal.SIGINT] + ([signal.SIGBREAK] if sys.platform == "win32" else [])
    handlers = {sig: signal.signal(sig, stop) for sig in signals}
    env = model = logger = None
    training_start = None
    initial_steps = 0
    exit_code = 0
    stop_reason = "step_cap"
    time_budget = None
    awake = False

    class CheckpointCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.saved_steps = initial_steps
            self.saved_time = perf_counter()
            self.snapshot_steps = initial_steps
            self.reward_progress = 0.0
            self.milestone_saved = False

        def _on_rollout_start(self):
            # SB3 calls this before collection, after the previous train() has finished.
            step = self.model.num_timesteps
            if stop_requested:
                raise StopAtBoundary("signal")
            if (directory / "stop.requested").is_file():
                raise StopAtBoundary("stop_file")
            if a.until_stopped and shutil.disk_usage(directory).free < 2 * 1024**3:
                raise StopAtBoundary("disk_reserve")
            if time_budget is not None and step > initial_steps and perf_counter() - training_start >= time_budget:
                raise StopAtBoundary("time_limit")
            snapshot_due = bool(snapshot_paths) and step - self.snapshot_steps >= a.opponent_snapshot_steps
            milestone_due = bool(a.save_at_utc) and not self.milestone_saved and datetime.now(timezone.utc) >= datetime.fromisoformat(a.save_at_utc)
            first_continuous_save = a.until_stopped and self.saved_steps == initial_steps
            if step > self.saved_steps and (first_continuous_save or snapshot_due or step - self.saved_steps >= a.checkpoint_steps
                                             or milestone_due or perf_counter() - self.saved_time >= 60 * a.checkpoint_minutes):
                path = publish_checkpoint(self.model, directory)
                print(f"Checkpoint: {path.name}", flush=True)
                self.saved_steps, self.saved_time = step, perf_counter()
                manifest.update(last_checkpoint=path.name, last_saved_utc=timestamp(), last_saved_steps=step)
                if milestone_due:
                    self.milestone_saved = True
                    manifest["scheduled_save"] = dict(requested_utc=a.save_at_utc, completed_utc=timestamp(), checkpoint=path.name)
                    write_json(directory / "scheduled-save.json", manifest["scheduled_save"])
                    print("Scheduled save complete; training continues.", flush=True)
                write_json(manifest_path, manifest)
                if snapshot_due:
                    env.snapshots.append(PPO.load(path, device="cpu").policy)
                    self.snapshot_steps = step
                    print(f"Self-play snapshot: {path.name} (pool size {len(env.snapshots)})", flush=True)
            if a.reward_anneal_from is not None:
                progress = min(1.0, max(0.0, (step - a.reward_anneal_from) / a.reward_anneal_steps))
                if progress - self.reward_progress >= 0.01 or (progress == 1 and self.reward_progress < 1):
                    env.env_method("set_reward_progress", progress)
                    self.reward_progress = progress
                self.logger.record("curriculum/reward_shift", self.reward_progress)
            if snapshot_paths:
                self.logger.record("curriculum/snapshot_pool_size", len(env.snapshots))

        def _on_step(self):
            return True

        def _on_rollout_end(self):
            episodes = self.model.ep_info_buffer
            if episodes:
                for key in METRICS:
                    self.logger.record(f"soccar/{key}_mean", sum(e[key] for e in episodes) / len(episodes))

    try:
        if a.keep_awake and sys.platform == "win32":
            import ctypes
            if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
                raise OSError("Windows refused the training sleep-prevention request.")
            awake = True
        frozen = PPO.load(rival, device="cpu") if rival and arena.frozen_probability > 0 else None
        env = ArenaVecEnv(arena, a.workers, frozen)
        if resume is None:
            model = PPO("MlpPolicy", env, device=a.device, seed=a.seed, verbose=1,
                        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])), **ppo)
        else:
            model = PPO.load(resume, env=env, device=a.device, seed=a.seed, verbose=1, **ppo)
            # The optimizer state is restored; use the new run's LR schedule.
            for group in model.policy.optimizer.param_groups:
                group["lr"] = a.learning_rate
            # Episode stats belong to this run's opponent mix and curriculum.
            model.ep_info_buffer = None
            model.ep_success_buffer = None
        initial_steps = model.num_timesteps
        if snapshot_paths:
            history = [PPO.load(path, device="cpu").policy for path in snapshot_paths]
            env.configure_self_play(model.policy, history, a.seed)
            print(f"Self-play: 80% current, 20% historical; {len(history)} starting snapshots", flush=True)
        env.seed(a.seed)
        logger = configure(str(directory / "metrics"), ["stdout", "csv", "tensorboard"])
        model.set_logger(logger)
        manifest.update(status="training", initial_steps=initial_steps)
        if a.hours is not None:
            now = datetime.now(timezone.utc)
            deadline = now + timedelta(hours=a.hours)
            if a.deadline_utc:
                deadline = min(deadline, datetime.fromisoformat(a.deadline_utc))
            time_budget = max(0.0, (deadline - now).total_seconds())
            manifest["deadline_utc"] = deadline.isoformat()
        write_json(manifest_path, manifest)
        training_start = perf_counter()
        try:
            model.learn(total_timesteps=sys.maxsize if a.until_stopped else a.steps, reset_num_timesteps=resume is None,
                        callback=CheckpointCallback(), log_interval=1)
        except StopAtBoundary as stop_event:
            stop_reason = str(stop_event)
        if stop_requested:
            stop_reason = "signal"
            exit_code = 130
        if model.num_timesteps > initial_steps:
            path = publish_checkpoint(model, directory)
            print(f"Checkpoint: {path}", flush=True)
            manifest.update(last_checkpoint=path.name, last_saved_utc=timestamp(), last_saved_steps=model.num_timesteps)
        else:
            path = None
        seconds = max(1e-9, perf_counter() - training_start)
        manifest.update(status="interrupted" if exit_code else "complete", finished_utc=timestamp(),
                        final_steps=model.num_timesteps, training_seconds=round(seconds, 3),
                        stop_reason=stop_reason,
                        transitions_per_second=round((model.num_timesteps - initial_steps) / seconds, 1),
                        checkpoint=path.name if path else None)
        print(json.dumps({k: manifest[k] for k in ("status", "final_steps", "transitions_per_second")}), flush=True)
    except BaseException as exc:
        # Keep the last fully published checkpoint after an unexpected failure.
        manifest.update(status="failed", finished_utc=timestamp(), error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if awake:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        try:
            write_json(manifest_path, manifest)
        finally:
            try:
                if logger is not None:
                    logger.close()
            finally:
                try:
                    if env is not None:
                        env.close()
                finally:
                    for sig, previous in handlers.items():
                        signal.signal(sig, previous)
    if baseline and path is not None:
        from coaching import benchmark, full_matches, passes_guard

        print("Evaluating final checkpoint on 24 held-out starts per drill.", flush=True)
        old, new = PPO.load(baseline, device="cpu"), PPO.load(path, device="cpu")
        before = benchmark(old, 24, 104391)
        after = benchmark(new, 24, 104391)
        write_json(directory / "coaching-comparison.json", dict(
            baseline=str(baseline), candidate=str(path), seed=104391, before=before, after=after,
            passes_regression_guard=passes_guard(before, after), rank_measured=False))
        print("Evaluating full five-minute simulator matches against fixed opponents.", flush=True)
        write_json(directory / "coaching-matches.json", dict(
            baseline=str(baseline), candidate=str(path), seed=203671, regulation_seconds=300,
            before=full_matches(old, 203671), after=full_matches(new, 203671), rank_measured=False))
    return exit_code


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
