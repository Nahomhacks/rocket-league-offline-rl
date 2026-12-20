"""Record fresh runs of selected starts in a checkpoint's evaluation report."""

import argparse
import os
from dataclasses import fields
from pathlib import Path

from run_io import load_contract, write_json

# Each clip refers to a row from the original held-out evaluation.
CLIPS = (
    ("Defensive start · blue scores", "chase", "defense", 71102, 0),
    ("Kickoff · orange scores", "shadow", "kickoff", 71104, 1),
    ("Missed stop · blue concedes", "pressure", "defense", 71110, 0),
    ("Attack drill · goal with zero touches", "chase", "attack", 71104, 0),
)


def record_frame(env):
    state = env.rlgym.state
    cars = sorted(state.cars.values(), key=lambda car: car.team_num)
    return dict(
        ball=[round(float(v), 2) for v in state.ball.position],
        cars=[[*(round(float(v), 2) for v in car.physics.position),
               *(round(float(v), 4) for v in car.physics.forward[:2]),
               round(float(car.boost_amount), 1), bool(car.is_demoed)] for car in cars],
        touches=env.touches,
        pads="".join("1" if timer <= 0 else "0" for timer in state.boost_pad_timers),
    )


def field_geometry():
    from rlgym.rocket_league.common_values import (
        BACK_NET_Y, BACK_WALL_Y, BALL_RADIUS, BOOST_LOCATIONS, GOAL_CENTER_TO_POST, SIDE_WALL_X,
    )
    return dict(width=SIDE_WALL_X, length=BACK_WALL_Y, net=BACK_NET_Y,
                goal=GOAL_CENTER_TO_POST, radius=BALL_RADIUS, pads=BOOST_LOCATIONS)


def capture(report_path: Path) -> Path:
    import json

    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    import torch
    from stable_baselines3 import PPO
    from rlgym.rocket_league.common_values import TICKS_PER_SECOND
    from arena import ArenaConfig, POLICY_SCHEMA, SoccarEnv

    report = json.loads(report_path.read_text(encoding="utf-8"))
    checkpoint, manifest = load_contract(report_path.with_name(report["model"]), POLICY_SCHEMA)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    policy = PPO.load(checkpoint, device="cpu")
    config_fields = {item.name for item in fields(ArenaConfig)}
    config = {k: v for k, v in manifest["arena"].items() if k in config_fields}
    config["opponent_checkpoint"] = None
    clips = []
    for title, opponent, scenario, seed, team in CLIPS:
        group = next(g for g in report["results"] if (g["opponent"], g["scenario"]) == (opponent, scenario))
        reference = next(row for row in group["rows"] if (row["seed"], row["team"]) == (seed, team))
        env = SoccarEnv(ArenaConfig(**{**config, "opponent": opponent}))
        try:
            obs, _ = env.reset(seed=seed, options={"scenario": scenario, "team": team})
            frames = []
            done = truncated = False
            while True:
                frames.append(record_frame(env))
                if done or truncated:
                    break
                action = int(policy.predict(obs, deterministic=True)[0].item())
                obs, _, done, truncated, outcome = env.step(action)
            for key in ("scored", "conceded", "timeout", "touches"):
                if outcome[key] != reference[key]:
                    raise ValueError(f"{title}: {key} differs from the evaluated episode.")
            clips.append(dict(title=title, opponent=opponent, scenario=scenario, seed=seed,
                              team=team, outcome=outcome, frames=frames))
        finally:
            env.close()
    output = checkpoint.parent / "gameplay.json"
    write_json(output, dict(
        checkpoint=checkpoint.name, report=report_path.name,
        dt=config["action_repeat"] / TICKS_PER_SECOND,
        field=field_geometry(),
        clips=clips,
    ))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    print(capture(parser.parse_args().report.resolve(strict=True)))
