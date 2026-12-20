"""Evaluate a local checkpoint on held-out, mirrored RocketSim 1v1 episodes."""

import argparse
import os
from collections import Counter
from math import sqrt
from uuid import uuid4

from run_io import load_contract, timestamp, write_json


def wilson(wins: int, n: int) -> list[float]:
    z = 1.959964
    p = wins / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    delta = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, center - delta), 4), round(min(1.0, center + delta), 4)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", help="Run folder, latest.json or numbered ZIP under runs/")
    p.add_argument("--opponent", choices=("suite", "chase", "pressure", "shadow"), default="suite")
    p.add_argument("--opponent-checkpoint", help="Add a frozen policy as an evaluation opponent.")
    p.add_argument("--scenario", choices=("suite", "kickoff", "attack", "defense"), default="suite")
    p.add_argument("--episodes", type=int, default=24, help="Even number per opponent/scenario; matched across sides.")
    p.add_argument("--seed", type=int, default=71_101)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    if a.episodes < 2 or a.episodes % 2 or not (0 <= a.seed < 2**32 - a.episodes):
        p.error("Use a positive even episode count and a seed in uint32 range.")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    import torch
    from stable_baselines3 import PPO
    from arena import ArenaConfig, OPPONENTS, POLICY_SCHEMA, SCENARIOS, SoccarEnv

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable.")
    path, manifest = load_contract(a.checkpoint, POLICY_SCHEMA)
    repeat = manifest["arena"]["action_repeat"]
    rival = load_contract(a.opponent_checkpoint, POLICY_SCHEMA, repeat)[0] if a.opponent_checkpoint else None
    if rival == path:
        p.error("Use two different checkpoints for a head-to-head comparison.")
    agent = PPO.load(path, device=a.device)
    frozen = PPO.load(rival, device="cpu") if rival else None
    opponents = list(OPPONENTS) if a.opponent == "suite" else [a.opponent]
    if rival is not None:
        opponents.append("frozen")
    scenarios = SCENARIOS if a.scenario == "suite" else (a.scenario,)
    results = []
    for style in opponents:
        env = SoccarEnv(ArenaConfig(
            action_repeat=repeat, gamma=manifest["arena"]["gamma"],
            timeout_seconds=manifest["arena"]["timeout_seconds"],
            no_touch_seconds=manifest["arena"]["no_touch_seconds"],
            opponent="chase" if style == "frozen" else style,
            opponent_checkpoint=str(rival) if style == "frozen" else None, frozen_probability=1.0,
        ))
        try:
            for scenario in scenarios:
                rows = []
                for i in range(a.episodes):
                    seed, team = a.seed + i // 2, i % 2
                    obs, _ = env.reset(seed=seed, options={"scenario": scenario, "team": team})
                    episode_return = 0.0
                    while True:
                        action = agent.predict(obs, deterministic=True)[0]
                        opponent_action = (frozen.predict(env.obs[env.enemy], deterministic=True)[0].item()
                                           if env.style == "frozen" else None)
                        obs, reward, terminated, truncated, info = env.step(action.item(), rival_action=opponent_action)
                        episode_return += reward
                        if terminated or truncated:
                            break
                    rows.append(dict(seed=seed, team=team, shaped_return=round(episode_return, 4), **info))
                tally = Counter()
                for row in rows:
                    tally.update({k: row[k] for k in ("scored", "conceded", "timeout", "save_proxies",
                                                       "threat_entries", "touches")})
                # A blue/orange pair may be correlated. Use the per-seed pair
                # success rate for a simple approximate interval, not 2n trials.
                sweep = sum(rows[i]["scored"] and rows[i + 1]["scored"] for i in range(0, len(rows), 2))
                both = sum(rows[i]["conceded"] and rows[i + 1]["conceded"] for i in range(0, len(rows), 2))
                result = dict(opponent=style, scenario=scenario, episodes=a.episodes, **tally,
                              goal_rate=round(tally["scored"] / a.episodes, 4),
                              concede_rate=round(tally["conceded"] / a.episodes, 4),
                              mirrored_sweeps_for=sweep, mirrored_sweeps_against=both,
                              paired_sweep_rate_ci95=wilson(sweep, a.episodes // 2), rows=rows)
                results.append(result)
                print(f"{style:8} {scenario:8} W/L/T {tally['scored']}/{tally['conceded']}/{tally['timeout']}"
                      f"  saves/threat entries {tally['save_proxies']}/{tally['threat_entries']}", flush=True)
        finally:
            env.close()
    report = path.parent / f"evaluation-{uuid4().hex[:8]}.json"
    write_json(report, dict(created_utc=timestamp(), model=path.name, options=vars(a),
                            opponent_checkpoint=str(rival) if rival else None, results=results))
    print(f"Evaluation: {report}", flush=True)


if __name__ == "__main__":
    main()
