"""Adapt Gymnasium's shared-memory spawn workers to SB3 VecEnv semantics."""

from functools import partial

import numpy as np
from gymnasium import spaces
from gymnasium.vector import AsyncVectorEnv, AutoresetMode
from stable_baselines3.common.vec_env import VecEnv

from arena import make_worker


def _unbatch(infos, index):
    row = {}
    for key, values in infos.items():
        if key.startswith("_") or not infos[f"_{key}"][index]:
            continue
        row[key] = _unbatch(values, index) if isinstance(values, dict) else values[index]
    return row


class ArenaVecEnv(VecEnv):
    """The learner sees one Discrete action and one observation per worker."""

    def __init__(self, config, workers, frozen_policy=None):
        self.frozen_policy = frozen_policy
        self.current_policy = None
        self.snapshots = []
        self.arenas = AsyncVectorEnv(
            [partial(make_worker, config, rank) for rank in range(workers)],
            context="spawn", shared_memory=True, copy=True, autoreset_mode=AutoresetMode.SAME_STEP,
        )
        try:
            space = self.arenas.single_observation_space
            obs = spaces.Box(-np.inf, np.inf, shape=space.shape[1:], dtype=np.float32)
            action = spaces.Discrete(int(self.arenas.single_action_space.nvec[0]))
            if frozen_policy is not None and (frozen_policy.observation_space != obs
                                               or frozen_policy.action_space != action):
                raise ValueError("Frozen opponent policy does not match this arena's spaces.")
            super().__init__(workers, obs, action)
        except BaseException:
            self.arenas.close(timeout=5, terminate=True)
            raise

    def configure_self_play(self, current_policy, snapshots, seed):
        if not snapshots:
            raise ValueError("Self-play needs at least one historical snapshot.")
        self.current_policy = current_policy
        self.snapshots = list(snapshots)
        self.opponent_rng = np.random.default_rng(seed)
        self.opponents = np.full(self.num_envs, -1, dtype=np.int64)

    def _assign_opponent(self, index, reset_info):
        historical = reset_info["opponent_slot"] == 1
        self.opponents[index] = self.opponent_rng.integers(len(self.snapshots)) if historical else -1

    def reset(self):
        # SB3 seed()/set_options() apply to the next explicit reset.
        options = self._options[0]
        if any(option != options for option in self._options):
            raise ValueError("Use the same Gymnasium reset options for all workers.")
        self.arenas.reset_async(seed=self._seeds, options=options)
        self.pairs, infos = self.arenas.reset_wait(timeout=60)
        self.reset_infos = [_unbatch(infos, i) for i in range(self.num_envs)]
        if self.current_policy is not None:
            for index, info in enumerate(self.reset_infos):
                self._assign_opponent(index, info)
        self._reset_seeds()
        self._reset_options()
        return self.pairs[:, 0].copy()

    def step_async(self, actions):
        paired = np.zeros((self.num_envs, 2), dtype=np.int64)
        paired[:, 0] = actions
        if self.current_policy is not None:
            # Freeze the historical choice per episode. Current weights are
            # fixed throughout the rollout and updated by PPO between rollouts.
            for slot in np.unique(self.opponents):
                mask = self.opponents == slot
                policy = self.current_policy if slot == -1 else self.snapshots[slot]
                paired[mask, 1] = policy.predict(self.pairs[mask, 1], deterministic=False)[0]
        elif self.frozen_policy is not None:
            paired[:, 1] = self.frozen_policy.predict(self.pairs[:, 1], deterministic=True)[0]
        self.arenas.step_async(paired)

    def step_wait(self):
        self.pairs, rewards, terminated, truncated, infos = self.arenas.step_wait(timeout=60)
        dones = terminated | truncated
        rows = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(dones):
            row = _unbatch(infos, i)
            final = row.pop("final_info")
            final["terminal_observation"] = row.pop("final_obs")[0]
            final["TimeLimit.truncated"] = bool(truncated[i] and not terminated[i])
            self.reset_infos[i] = row
            if self.current_policy is not None:
                self._assign_opponent(i, row)
            rows[i] = final
        return self.pairs[:, 0].copy(), rewards.astype(np.float32, copy=False), dones, rows

    def close(self):
        self.arenas.close(timeout=5)

    def get_attr(self, attr_name, indices=None):
        if attr_name == "render_mode":
            return [None for _ in self._get_indices(indices)]
        self.arenas.call_async(attr_name)
        values = self.arenas.call_wait(timeout=60)
        return [values[i] for i in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        ranks = list(self._get_indices(indices))
        self.arenas.call_async("set_selected", ranks, attr_name, value)
        self.arenas.call_wait(timeout=60)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        ranks = list(self._get_indices(indices))
        self.arenas.call_async("call_selected", ranks, method_name, method_args, method_kwargs)
        values = self.arenas.call_wait(timeout=60)
        return [values[i] for i in ranks]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]
