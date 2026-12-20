"""Compare two checkpoints on matched starts and record synchronized replays."""

import argparse
import os
from pathlib import Path

from capture_gameplay import field_geometry, record_frame
from run_io import load_contract, timestamp, write_json

SCENARIOS = ("wall", "air", "kickoff")
TEST_SEED = 94_261
TEST_EPISODES = 24


def play_episode(env, policy, scenario, seed, team, record):
    from rlgym.rocket_league.common_values import SIDE_WALL_X

    obs, _ = env.reset(seed=seed, options={"scenario": scenario, "team": team})
    frames = [record_frame(env)] if record else []
    elevated_contact = wall_contact = False
    while True:
        action = policy.predict(obs, deterministic=True)[0].item()
        obs, _, goal, timeout, outcome = env.step(action)
        state = env.rlgym.state
        car = state.cars[env.learner]
        if car.ball_touches:
            x, _, z = state.ball.position
            elevated_contact |= bool(z >= 220 and car.physics.position[2] >= 110)
            wall_contact |= bool(abs(x) >= SIDE_WALL_X - 400 and z >= 220)
        if record:
            frames.append(record_frame(env))
        if goal or timeout:
            outcome.update(elevated_contact=int(elevated_contact), wall_contact=int(wall_contact))
            return outcome, frames


def summarize(rows):
    return dict(
        episodes=len(rows),
        contacted=sum(row["touches"] > 0 for row in rows),
        contact_goals=sum(row["touches"] > 0 and row["scored"] for row in rows),
        **{key: sum(row[key] for row in rows) for key in
           ("scored", "conceded", "timeout", "elevated_contact", "wall_contact")},
    )


def compare(baseline, candidate, episodes=TEST_EPISODES):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    import torch
    from stable_baselines3 import PPO
    from rlgym.rocket_league.common_values import TICKS_PER_SECOND
    from arena import ArenaConfig, POLICY_SCHEMA, SoccarEnv

    if episodes < 2 or episodes % 2:
        raise ValueError("Use a positive even episode count for matched blue and orange starts.")
    after_path, manifest = load_contract(candidate, POLICY_SCHEMA)
    setup = manifest["arena"]
    repeat = setup["action_repeat"]
    before_path, _ = load_contract(baseline, POLICY_SCHEMA, repeat)
    if before_path == after_path:
        raise ValueError("Choose two different checkpoints.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    policies = {label: PPO.load(path, device="cpu")
                for label, path in (("before", before_path), ("after", after_path))}
    env = SoccarEnv(ArenaConfig(action_repeat=repeat, gamma=setup["gamma"],
                             timeout_seconds=setup["timeout_seconds"], no_touch_seconds=setup["no_touch_seconds"],
                             opponent="pressure"))
    results, clips = [], []
    try:
        for scenario in SCENARIOS:
            pairs = []
            for index in range(episodes):
                seed, team = TEST_SEED + index // 2, index % 2
                pair = dict(seed=seed, team=team)
                clip = dict(title=f"{scenario.title()} start", opponent="pressure", scenario=scenario,
                            seed=seed, team=team)
                for label, policy in policies.items():
                    outcome, frames = play_episode(env, policy, scenario, seed, team, record=index == 0)
                    pair[label] = outcome
                    if frames:
                        clip[label] = dict(outcome=outcome, frames=frames)
                if index == 0:
                    if clip["before"]["frames"][0] != clip["after"]["frames"][0]:
                        raise ValueError(f"{scenario} replay starts were not identical.")
                    clips.append(clip)
                pairs.append(pair)
            summaries = {label: summarize([pair[label] for pair in pairs]) for label in policies}
            results.append(dict(scenario=scenario, pairs=pairs, **summaries))
            print(f"{scenario}: {episodes} matched starts per checkpoint", flush=True)
    finally:
        env.close()
    report = dict(created_utc=timestamp(), before=before_path.name, after=after_path.name,
                  opponent="pressure", seed=TEST_SEED, episodes=episodes, results=results)
    replay = dict(checkpoint=after_path.name, before_checkpoint=before_path.name, dt=repeat / TICKS_PER_SECOND,
                  field=field_geometry(), clips=clips,
                  comparison=[{k: v for k, v in result.items() if k != "pairs"} for result in results])
    return report, replay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episodes", type=int, default=TEST_EPISODES)
    args = parser.parse_args()
    report, replay = compare(args.baseline, args.candidate, args.episodes)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "comparison.json", report)
    write_json(args.output / "gameplay.json", replay)
