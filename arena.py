"""Public RLGym components with a Gymnasium adapter for one learner in 1v1."""

import multiprocessing as mp
import signal
import sys
from dataclasses import dataclass
from math import atan2, hypot, pi
from time import perf_counter

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from rlgym.api import RLGym, StateMutator
from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import (
    BACK_NET_Y, BACK_WALL_Y, BALL_MAX_SPEED, BALL_RESTING_HEIGHT, BLUE_TEAM, CAR_MAX_ANG_VEL,
    CEILING_Z, ORANGE_TEAM, SIDE_WALL_X, TICKS_PER_SECOND,
)
from rlgym.rocket_league.done_conditions import (
    AnyCondition, GoalCondition, NoTouchTimeoutCondition, TimeoutCondition,
)
from rlgym.rocket_league.obs_builders import DefaultObs
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence

from reward import DisciplinedReward, predicts_low_shot

POLICY_SCHEMA = "soccar-1v1-defaultobs-v1"
OPPONENTS = ("chase", "pressure", "shadow")
SCENARIOS = ("kickoff", "attack", "defense")
MECHANICS_SCENARIOS = ("air", "wall")
PRACTICE_SCENARIOS = SCENARIOS + MECHANICS_SCENARIOS + ("recovery",)
METRICS = ("scored", "conceded", "timeout", "touches", "save_proxies", "threat_entries",
           "mean_boost", "sim_seconds", "air_start", "wall_start", "self_play", "historical_play")


@dataclass(frozen=True)
class ArenaConfig:
    action_repeat: int = 8
    gamma: float = 0.995
    timeout_seconds: int = 45
    no_touch_seconds: int = 12
    drill_probability: float = 0.35
    opponent: str = "mixed"
    opponent_checkpoint: str | None = None
    frozen_probability: float = 0.40
    contact_curriculum: bool = False
    mechanics_probability: float = 0.0
    historical_probability: float | None = None
    scenario_weights: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.scenario_weights is not None:
            weights = np.asarray(self.scenario_weights, dtype=float)
            if weights.shape != (len(PRACTICE_SCENARIOS),) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
                raise ValueError("Scenario weights must be six finite nonnegative values with positive sum.")


def _vector(x, y, z):
    return np.array([x, y, z], dtype=np.float32)


class SeededStarts(StateMutator[GameState]):
    """Seeded mirror kickoffs and ball-in-play ground scenarios."""

    rng: np.random.Generator
    scenario: str
    learner_team: int

    def __init__(self, stationary_attack: bool = False):
        self.stationary_attack = stationary_attack

    def apply(self, state: GameState, shared_info: dict) -> None:
        if self.scenario == "recovery":
            self._recovery_start(state)
            return
        if self.scenario in MECHANICS_SCENARIOS:
            self._mechanics_start(state)
            return
        idx = int(self.rng.integers(len(KickoffMutator.SPAWN_BLUE_POS)))
        state.ball.position = _vector(0, 0, BALL_RESTING_HEIGHT)
        state.ball.linear_velocity = _vector(0, 0, 0)
        state.ball.angular_velocity = _vector(0, 0, 0)
        for car in state.cars.values():
            blue = car.team_num == BLUE_TEAM
            car.physics.position = (KickoffMutator.SPAWN_BLUE_POS if blue
                                    else KickoffMutator.SPAWN_ORANGE_POS)[idx].copy()
            yaw = (KickoffMutator.SPAWN_BLUE_YAW if blue else KickoffMutator.SPAWN_ORANGE_YAW)[idx]
            car.physics.euler_angles = _vector(0, yaw, 0)
            car.physics.linear_velocity = _vector(0, 0, 0)
            car.physics.angular_velocity = _vector(0, 0, 0)
            car.boost_amount = 33.3
        if self.scenario == "kickoff":
            return

        defending_team = self.learner_team if self.scenario == "defense" else 1 - self.learner_team
        sign = 1 if defending_team == BLUE_TEAM else -1
        x = float(self.rng.uniform(-1550, 1550))
        y = float(self.rng.uniform(-2850, -1700))
        vx = float(self.rng.uniform(-275, 275))
        vy = float(self.rng.uniform(-1450, -400))
        state.ball.position = _vector(sign * x, sign * y, BALL_RESTING_HEIGHT)
        state.ball.linear_velocity = _vector(sign * vx, sign * vy, 0)
        if self.stationary_attack and self.scenario == "attack":
            state.ball.linear_velocity[:] = 0
        for car in state.cars.values():
            if car.team_num == defending_team:
                # Defender begins goal side with a lateral recovery to make.
                cx, cy = x * 0.45 + float(self.rng.uniform(-950, 950)), -4210.0
            else:
                cx, cy = x + float(self.rng.uniform(-800, 800)), y + 1250.0
            car.physics.position = _vector(sign * cx, sign * cy, 17.0)
            car.physics.euler_angles = _vector(0, atan2(sign * (y - cy), sign * (x - cx)), 0)
            car.boost_amount = float(self.rng.uniform(12, 62))

    def _recovery_start(self, state: GameState) -> None:
        # A reproducible tumble above open field; all car state comes from a
        # fresh official FixedTeamSizeMutator reset, never a previous episode.
        direction = 1 if self.learner_team == BLUE_TEAM else -1
        state.ball.position = _vector(self.rng.uniform(-1200, 1200), 0, BALL_RESTING_HEIGHT)
        state.ball.linear_velocity = _vector(0, 0, 0)
        state.ball.angular_velocity = _vector(0, 0, 0)
        for car in state.cars.values():
            learner = car.team_num == self.learner_team
            car.physics.position = _vector(self.rng.uniform(-1500, 1500),
                                           direction * (-1800 if learner else 2500),
                                           self.rng.uniform(500, 1000) if learner else 17)
            car.physics.euler_angles = _vector(self.rng.uniform(-1.0, 1.0) if learner else 0,
                                               direction * pi / 2,
                                               self.rng.uniform(-pi, pi) if learner else 0)
            car.physics.linear_velocity = _vector(self.rng.uniform(-350, 350), direction * 600, 0) if learner else _vector(0, 0, 0)
            car.physics.angular_velocity = _vector(0, 0, 0)
            car.boost_amount = 35

    def _mechanics_start(self, state: GameState) -> None:
        rng = self.rng
        attack = 1 if self.learner_team == BLUE_TEAM else -1
        lateral = float(rng.choice((-1, 1)))
        ball_y = attack * float(rng.uniform(-1350, 1250))
        wall = self.scenario == "wall"
        if wall:
            ball_x = lateral * (SIDE_WALL_X - 105)
            ball_z = float(rng.uniform(390, 760))
            ball_velocity = _vector(0, attack * rng.uniform(475, 750), rng.uniform(-40, 40))
        else:
            ball_x = float(rng.uniform(-1550, 1550))
            ball_z = float(rng.uniform(350, 1030))
            ball_velocity = _vector(rng.uniform(-160, 160), attack * rng.uniform(130, 480),
                                    rng.uniform(-40, 180))
        state.ball.position = _vector(ball_x, ball_y, ball_z)
        state.ball.linear_velocity = ball_velocity
        state.ball.angular_velocity = _vector(0, 0, 0)
        for car in state.cars.values():
            learner = car.team_num == self.learner_team
            car.physics.angular_velocity = _vector(0, 0, 0)
            car.boost_amount = float(rng.uniform(45, 85))
            if wall and learner:
                # Point down the sidewall. The car roof faces inward.
                car.physics.position = _vector(lateral * (SIDE_WALL_X - 18),
                                               ball_y - attack * rng.uniform(480, 720), ball_z)
                forward = _vector(0, attack, 0)
                up = _vector(-lateral, 0, 0)
                car.physics.rotation_mtx = np.column_stack((forward, np.cross(up, forward), up))
                car.physics.linear_velocity = _vector(0, attack * rng.uniform(850, 1120), 0)
            else:
                x = float(np.clip(ball_x + rng.uniform(-470, 470), -3250, 3250))
                y = ball_y + attack * (rng.uniform(1050, 1500) if not learner else -rng.uniform(530, 850))
                yaw = atan2(ball_y - y, ball_x - x)
                car.physics.position = _vector(x, y, 17)
                car.physics.euler_angles = _vector(0, yaw, 0)
                car.physics.linear_velocity = _vector(0, 0, 0)


class GroundOpponent:
    """Three deterministic baselines over the same official discrete controls."""

    def __init__(self):
        table = LookupTableAction.make_lookup_table()
        self.actions = {(int(row[0]), int(row[1]), bool(row[6]), bool(row[7])): i
                        for i, row in enumerate(table) if row[2] == row[4] == row[5] == 0}

    def act(self, state: GameState, agent, style: str) -> int:
        car = state.cars[agent]
        side = 1 if car.team_num == BLUE_TEAM else -1
        x, y = (side * float(v) for v in car.physics.position[:2])
        bx, by = (side * float(v) for v in state.ball.position[:2])
        vx, vy = (side * float(v) for v in state.ball.linear_velocity[:2])
        distance = hypot(bx - x, by - y)
        lead = min(0.6, distance / 3400.0) if style != "chase" else 0.10
        tx = float(np.clip(bx + vx * lead, -SIDE_WALL_X + 170, SIDE_WALL_X - 170))
        ty = float(np.clip(by + vy * lead, -BACK_WALL_Y + 180, BACK_WALL_Y - 180))
        if style == "shadow" and by < 600 and y > by - 400 and distance > 740:
            tx, ty = bx * 0.72, max(-BACK_WALL_Y + 300, by - 1000)
        elif style == "pressure" and distance > 690 and y > by - 700:
            tx, ty = tx + 0.20 * tx, max(-BACK_WALL_Y + 180, ty - 570)
        fx, fy = (side * float(v) for v in car.physics.forward[:2])
        dx, dy = tx - x, ty - y
        angle = atan2(fx * dy - fy * dx, fx * dx + fy * dy)
        steer = (1 if angle > 0 else -1) if abs(angle) > 0.12 else 0
        speed = hypot(*car.physics.linear_velocity[:2])
        target_distance = hypot(dx, dy)
        throttle = int(target_distance > 120 or speed < 120)
        handbrake = abs(angle) > 1.03 and speed > 650
        boost = bool(throttle and abs(angle) < pi / 8 and speed < 2150
                     and target_distance > 950 and car.boost_amount > 0)
        return self.actions[(throttle, steer, boost, handbrake)]


class SoccarEnv(gym.Env):
    """A single-agent view; both cars get an action on every simulator step."""

    metadata = {"render_modes": []}

    def __init__(self, config: ArenaConfig):
        self.config = config
        self.starts = SeededStarts(stationary_attack=config.contact_curriculum)
        self.reward_fn = DisciplinedReward(config.gamma, contact_curriculum=config.contact_curriculum)
        self.opponent = GroundOpponent()
        self.rlgym = RLGym(
            transition_engine=RocketSimEngine(rlbot_delay=True),
            state_mutator=MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1), self.starts),
            obs_builder=DefaultObs(
                zero_padding=1, pos_coef=np.array([1 / SIDE_WALL_X, 1 / BACK_NET_Y, 1 / CEILING_Z]),
                lin_vel_coef=1 / BALL_MAX_SPEED, ang_vel_coef=1 / CAR_MAX_ANG_VEL,
            ),
            action_parser=RepeatAction(LookupTableAction(), repeats=config.action_repeat),
            reward_fn=self.reward_fn,
            termination_cond=GoalCondition(),
            truncation_cond=AnyCondition(
                NoTouchTimeoutCondition(config.no_touch_seconds), TimeoutCondition(config.timeout_seconds)
            ),
        )
        # Use the official spaces. The IDs are ignored by these fixed builders.
        _, size = self.rlgym.observation_space("blue-0")
        _, n_actions = self.rlgym.action_space("blue-0")
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
        self.action_space = spaces.Discrete(n_actions)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.learner_team = (int(options["team"]) if "team" in options
                             else int(self.np_random.integers(2)))
        if self.learner_team not in (BLUE_TEAM, ORANGE_TEAM):
            raise ValueError("team must be 0 (blue) or 1 (orange)")
        if "scenario" in options:
            self.scenario = options["scenario"]
        elif self.config.scenario_weights is not None:
            weights = np.asarray(self.config.scenario_weights, dtype=float)
            self.scenario = str(self.np_random.choice(PRACTICE_SCENARIOS, p=weights / weights.sum()))
        elif self.config.mechanics_probability and self.np_random.random() < self.config.mechanics_probability:
            self.scenario = str(self.np_random.choice(MECHANICS_SCENARIOS))
        elif self.np_random.random() < self.config.drill_probability:
            self.scenario = str(self.np_random.choice(SCENARIOS[1:]))
        else:
            self.scenario = "kickoff"
        if self.scenario not in PRACTICE_SCENARIOS:
            raise ValueError(f"Unknown scenario: {self.scenario}")
        self.starts.rng, self.starts.scenario, self.starts.learner_team = (
            self.np_random, self.scenario, self.learner_team
        )
        self.obs = self.rlgym.reset()
        # Draw the opponent after placing the cars. The evaluation seed then
        # produces the same start against every opponent, including frozen ones.
        self.style = self.config.opponent
        self.opponent_slot = -1
        if self.config.historical_probability is not None:
            self.style = "frozen"
            self.opponent_slot = int(self.np_random.random() < self.config.historical_probability)
        elif self.config.opponent_checkpoint is not None and self.np_random.random() < self.config.frozen_probability:
            self.style = "frozen"
        elif self.style == "mixed":
            self.style = str(self.np_random.choice(OPPONENTS))
        self.learner = next(a for a, c in self.rlgym.state.cars.items() if c.team_num == self.learner_team)
        self.enemy = next(a for a in self.obs if a != self.learner)
        self.steps = self.touches = self.saves = self.threats = 0
        self.boost_sum = 0.0
        self.episode_return = 0.0
        self.episode_start = perf_counter()
        self.was_threatened = False
        info = {"opponent_slot": self.opponent_slot} if self.config.historical_probability is not None else {}
        return np.asarray(self.obs[self.learner], dtype=np.float32), info

    def step(self, action, *, rival_action=None):
        if self.style == "frozen":
            if rival_action is None:
                raise ValueError("The learner process must supply the frozen opponent action.")
            rival = rival_action
        else:
            rival = self.opponent.act(self.rlgym.state, self.enemy, self.style)
        self.obs, rewards, terminated, truncated = self.rlgym.step({
            self.learner: np.array([int(action)], dtype=np.int64),
            self.enemy: np.array([rival], dtype=np.int64),
        })
        state = self.rlgym.state
        car = state.cars[self.learner]
        self.steps += 1
        self.episode_return += rewards[self.learner]
        self.touches += car.ball_touches
        self.saves += self.reward_fn.last_terms[self.learner]["save"] > 0
        self.boost_sum += car.boost_amount
        side = -1 if self.learner_team == BLUE_TEAM else 1
        ball = tuple(map(float, (*state.ball.position, *state.ball.linear_velocity)))
        threatened = not state.goal_scored and predicts_low_shot(ball, side)
        self.threats += threatened and not self.was_threatened
        self.was_threatened = threatened
        goal = bool(terminated[self.learner])
        timeout = bool(truncated[self.learner]) and not goal
        info = {}
        if goal or timeout:
            scored = int(goal and side * ball[1] < 0)
            info = dict(scored=scored, conceded=int(goal) - scored, timeout=int(timeout),
                        touches=self.touches, save_proxies=self.saves, threat_entries=self.threats,
                        mean_boost=self.boost_sum / self.steps, sim_seconds=state.tick_count / TICKS_PER_SECOND,
                        air_start=int(self.scenario == "air"), wall_start=int(self.scenario == "wall"),
                        self_play=int(self.style == "frozen"), historical_play=int(self.opponent_slot == 1))
        return np.asarray(self.obs[self.learner], dtype=np.float32), float(rewards[self.learner]), goal, timeout, info

    def close(self):
        self.rlgym.close()

    def set_reward_progress(self, progress: float):
        self.reward_fn.set_curriculum_progress(progress)


class PairedSoccarEnv(SoccarEnv):
    """Worker wire format. Row zero is the learner, row one the rival."""

    def __init__(self, config: ArenaConfig, rank: int):
        super().__init__(config)
        self.rank = rank
        n_obs, = self.observation_space.shape
        n_actions = self.action_space.n
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(2, n_obs), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([n_actions, n_actions])

    def _pair(self):
        return np.stack((self.obs[self.learner], self.obs[self.enemy])).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        return self._pair(), info

    def step(self, action):
        _, reward, terminated, truncated, info = super().step(int(action[0]), rival_action=int(action[1]))
        if terminated or truncated:
            info["episode"] = dict(r=self.episode_return, l=self.steps, t=perf_counter() - self.episode_start,
                                   **info)
        return self._pair(), reward, terminated, truncated, info

    def call_selected(self, ranks, name, args, kwargs):
        if self.rank in ranks:
            return getattr(self, name)(*args, **kwargs)

    def set_selected(self, ranks, name, value):
        if self.rank in ranks:
            setattr(self, name, value)


def make_worker(config, rank):
    # Gymnasium also calls the first factory in the parent to inspect spaces.
    if mp.parent_process() is not None:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if sys.platform == "win32":
            signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    return PairedSoccarEnv(config, rank)
