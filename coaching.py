"""Success-filtered scripted demonstrations and guarded PPO preparation.

No video, professional player data, or human expertise is claimed. Teachers
choose from the existing 90 actions; saved checkpoints remain compatible.
"""

import argparse
import json
import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import torch
from stable_baselines3 import PPO
from rlgym.rocket_league.action_parsers import LookupTableAction

from arena import ArenaConfig, GroundOpponent, OPPONENTS, POLICY_SCHEMA, PRACTICE_SCENARIOS, SoccarEnv
from rlgym.rocket_league.common_values import TICKS_PER_SECOND
from run_io import load_contract, new_run, publish_checkpoint, timestamp, write_json


class SkillTeacher:
    """Feedback controllers, rather than blind time-based button macros."""

    def __init__(self):
        self.table = LookupTableAction.make_lookup_table()
        self.ground = GroundOpponent()

    def act(self, env):
        state, agent = env.rlgym.state, env.learner
        car = state.cars[agent]
        if not car.on_ground and car.physics.position[2] > 100:
            # Align the roof with world up, damp angular velocity in local axes.
            rotation = car.physics.rotation_mtx
            torque = rotation.T @ np.cross(car.physics.up, np.array([0., 0., 1.]))
            omega = rotation.T @ car.physics.angular_velocity
            desired = np.zeros(8)
            desired[2] = np.clip(-3 * torque[1] + 0.8 * omega[1], -1, 1)
            desired[4] = np.clip(3 * torque[0] - 0.8 * omega[0], -1, 1)
            weights = np.array([0.1, 0.1, 2, 1, 2, 15, 15, 0.1])
            return int(np.argmin(((self.table - desired) ** 2 * weights).sum(axis=1)))
        # A conservative ground kickoff/approach teacher. It does not claim to
        # execute speed flips, aerials, or outperform a competitive human.
        return self.ground.act(state, agent, "chase" if env.scenario == "kickoff" else "pressure")


def episode(env, actor, scenario, seed, team, collect=False):
    obs, _ = env.reset(seed=seed, options={"scenario": scenario, "team": team})
    observations, actions = [], []
    contacted = recovered = False
    recovery_time = None
    steps = 0
    while True:
        action = actor.act(env) if isinstance(actor, SkillTeacher) else int(actor.predict(obs, deterministic=True)[0])
        if collect and (scenario != "kickoff" or (not contacted and steps * env.config.action_repeat < 3 * TICKS_PER_SECOND)):
            observations.append(obs.copy())
            actions.append(action)
        obs, _, done, truncated, info = env.step(action)
        steps += 1
        car = env.rlgym.state.cars[env.learner]
        seconds = steps * env.config.action_repeat / TICKS_PER_SECOND
        if car.ball_touches > 0 and not contacted:
            first_touch = seconds
            contacted = True
        if car.on_ground and car.physics.up[2] > 0.8 and not recovered:
            recovered, recovery_time = True, seconds
        # Recovery demonstrations stop at successful landing; they must not
        # teach the post-landing controller under an unrelated success label.
        if scenario == "recovery" and (recovered or seconds >= 4):
            info = dict(scored=0, conceded=0, timeout=int(not recovered))
            break
        if done or truncated:
            break
    outcome = dict(contact=int(contacted), recovered=int(recovered), recovery_time=recovery_time,
                   scored=int(info.get("scored", 0)), conceded=int(info.get("conceded", 0)),
                   save_proxies=int(info.get("save_proxies", 0)), steps=steps)
    success = recovered if scenario == "recovery" else contacted and not outcome["conceded"]
    if scenario == "attack":
        success = contacted and bool(outcome["scored"])
    if scenario == "defense":
        success = outcome["save_proxies"] > 0 and not outcome["conceded"]
    if scenario == "kickoff":
        success = success and first_touch <= 3
    return outcome, observations if success else [], actions if success else []


def benchmark(model, episodes, seed, scenarios=PRACTICE_SCENARIOS):
    env = SoccarEnv(ArenaConfig(opponent="pressure", contact_curriculum=True))
    results = {}
    try:
        for scenario in scenarios:
            rows = [episode(env, model, scenario, seed + i // 2, i % 2)[0] for i in range(episodes)]
            results[scenario] = dict(episodes=episodes, **{
                key: sum(row[key] for row in rows)
                for key in ("contact", "recovered", "scored", "conceded", "save_proxies")})
            print(f"{scenario}: {results[scenario]}", flush=True)
    finally:
        env.close()
    return results


def passes_guard(before, after):
    """Exact same starts; a small pilot cannot prove a rank or significance."""
    return (after["kickoff"]["contact"] >= before["kickoff"]["contact"]
            and after["kickoff"]["conceded"] <= before["kickoff"]["conceded"]
            and sum(row["conceded"] for row in after.values()) <= sum(row["conceded"] for row in before.values())
            and after["wall"]["contact"] >= before["wall"]["contact"]
            and after["air"]["contact"] >= before["air"]["contact"]
            and after["recovery"]["recovered"] >= before["recovery"]["recovered"])


def full_matches(model, seed, games_per_opponent=4, regulation_seconds=300):
    """Timed simulator games with standard restarts; no rank or overtime claim."""
    results = {}
    for opponent in OPPONENTS:
        env = SoccarEnv(ArenaConfig(opponent=opponent, timeout_seconds=regulation_seconds,
                                    no_touch_seconds=regulation_seconds))
        games = []
        try:
            budget = regulation_seconds * TICKS_PER_SECOND // env.config.action_repeat
            for i in range(games_per_opponent):
                goals = conceded = restart = 0
                options = {"scenario": "kickoff", "team": i % 2}
                game_seed = seed + i // 2 * 10_000
                obs, _ = env.reset(seed=game_seed, options=options)
                for tick in range(budget):
                    action = int(model.predict(obs, deterministic=True)[0])
                    obs, _, done, timeout, info = env.step(action)
                    if done or timeout:
                        goals += info["scored"]
                        conceded += info["conceded"]
                        if tick + 1 < budget:
                            restart += 1
                            obs, _ = env.reset(seed=game_seed + restart, options=options)
                games.append(dict(team=i % 2, scored=goals, conceded=conceded))
        finally:
            env.close()
        results[opponent] = dict(
            wins=sum(g["scored"] > g["conceded"] for g in games),
            ties=sum(g["scored"] == g["conceded"] for g in games),
            losses=sum(g["scored"] < g["conceded"] for g in games),
            goal_differential=sum(g["scored"] - g["conceded"] for g in games), games=games)
        print(f"{opponent}: full matches {results[opponent]}", flush=True)
    return results


def prepare(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    path, original = load_contract(args.checkpoint, POLICY_SCHEMA, 8)
    model = PPO.load(path, device=args.device)
    directory = new_run()
    manifest = dict(original, status="coaching", created_utc=timestamp(), resume_from=str(path),
                    coaching=dict(source="scripted feedback controller; not human/pro demonstrations",
                                  seed=args.seed, episodes=args.episodes), checkpoint=None)
    write_json(directory / "run.json", manifest)
    print(f"Coaching output: {directory}", flush=True)
    # One-observation inference in a single arena is faster on CPU here.
    evaluator = PPO.load(path, device="cpu").policy
    before = benchmark(evaluator, args.episodes, args.seed + 10000)
    teacher = SkillTeacher()
    teacher_scores = benchmark(teacher, args.episodes, args.seed + 10000,
                               scenarios=("kickoff", "attack", "defense", "recovery"))
    eligible = []
    for scenario, score in teacher_scores.items():
        metric = {"recovery": "recovered", "attack": "scored", "defense": "save_proxies"}.get(scenario, "contact")
        if score[metric] > before[scenario][metric] and score["conceded"] <= before[scenario]["conceded"]:
            eligible.append(scenario)
    print(f"Teacher qualified scenarios: {eligible}", flush=True)
    env = SoccarEnv(ArenaConfig(opponent="pressure", contact_curriculum=True))
    observations, actions, accepted = [], [], {}
    try:
        for scenario in eligible:
            accepted[scenario] = 0
            for i in range(args.demo_episodes):
                _, obs, act = episode(env, teacher, scenario, args.seed + i // 2, i % 2, collect=True)
                if obs:
                    observations.extend(obs)
                    actions.extend(act)
                    accepted[scenario] += 1
    finally:
        env.close()
    after = before
    loss_values = []
    if observations:
        x, y = np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.int64)
        np.savez_compressed(directory / "demonstrations.npz", observations=x, actions=y)
        rng = np.random.default_rng(args.seed)
        # Use a separate small optimizer; do not train the value network on
        # imitation labels. PPO's Adam moments are reset for actor parameters.
        policy = model.policy
        parameters = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
        optimizer = torch.optim.Adam(parameters, lr=1e-5)
        anchor = PPO.load(path, device=args.device).policy
        policy.set_training_mode(True)
        for _ in range(args.bc_updates):
            indices = rng.integers(len(x), size=min(512, len(x)))
            obs = torch.as_tensor(x[indices], device=model.device)
            labels = torch.as_tensor(y[indices], device=model.device)
            distribution = policy.get_distribution(obs).distribution
            with torch.no_grad():
                reference = anchor.get_distribution(obs).distribution
            kl = torch.distributions.kl_divergence(reference, distribution).mean()
            loss = -distribution.log_prob(labels).mean() + 5.0 * kl
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 0.5)
            optimizer.step()
            loss_values.append(float(loss.detach()))
        policy.set_training_mode(False)
        for parameter in parameters:
            policy.optimizer.state.pop(parameter, None)
        evaluator.load_state_dict(model.policy.state_dict())
        after = benchmark(evaluator, args.episodes, args.seed + 10000)
    accepted_bc = bool(observations) and passes_guard(before, after) and after != before
    if not accepted_bc:
        model = PPO.load(path, device=args.device)
    # This is an imitation preparation checkpoint; no RL timesteps are invented.
    checkpoint = publish_checkpoint(model, directory)
    report = dict(before=before, teacher=teacher_scores, after_imitation=after,
                  imitation_accepted=accepted_bc, accepted_episodes=accepted,
                  demonstration_transitions=len(actions), losses=loss_values,
                  checkpoint=str(checkpoint), baseline=str(path),
                  caveat="Matched drill results, not a rank estimate. Guard data is validation, not final held-out testing.")
    write_json(directory / "coaching-report.json", report)
    manifest.update(status="complete", finished_utc=timestamp(), checkpoint=checkpoint.name,
                    final_steps=model.num_timesteps, coaching_result=report)
    write_json(directory / "run.json", manifest)
    print(json.dumps(dict(output=str(directory), imitation_accepted=accepted_bc,
                          demonstration_transitions=len(actions))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--demo-episodes", type=int, default=96)
    parser.add_argument("--bc-updates", type=int, default=200)
    parser.add_argument("--seed", type=int, default=83100)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.episodes < 2 or args.episodes % 2 or args.demo_episodes < 2 or args.bc_updates < 1:
        parser.error("Use an even episode count >=2, demo episodes >=2, and positive BC updates.")
    prepare(args)
