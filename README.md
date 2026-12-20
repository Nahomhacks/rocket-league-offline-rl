# Rocket League RL: offline Soccar 1v1

This project trains an SB3 PPO agent against active opponents in headless RocketSim. Every worker has its own RLGym v2 arena. Gymnasium spawns Windows processes and shares their observations in memory; the parent runs one batched policy and the PPO update on the RTX 4080. A frozen opponent, when selected, also runs as one batched policy in the parent. Workers do not load PyTorch or initialize CUDA.

RLGym v2 provides the per-arena API. The RLGym quick start's parallel learner belongs to **RLGym-PPO**; this project uses Gymnasium workers and an SB3 `VecEnv` bridge so Stable-Baselines3 remains the trainer. No Rocket League clients, Epic account, or separate collision-mesh downloads are needed for this setup. Use the trained policy for offline experiments. The project does not include an in-game RLBot adapter or online matchmaking.

## Install on Windows x64

Use PowerShell, 64-bit Python 3.11, and an NVIDIA driver that supports CUDA 12.8. The PyTorch wheel ships the CUDA runtime. Allow several GB for installation and checkpoints. If the vault already contains the working `.venv`, jump to the CUDA check or smoke test.

```powershell
git clone https://github.com/Nahomhacks/rocket-league-offline-rl.git
Set-Location rocket-league-offline-rl
py -3.11 --version
nvidia-smi

$env:TEMP = Join-Path (Get-Location) '.tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null

py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --disable-pip-version-check --no-cache-dir 'pip==26.1.2'
& $py -m pip install --disable-pip-version-check --no-cache-dir --no-deps 'torch==2.9.1+cu128' --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install --disable-pip-version-check --no-cache-dir -r requirements.txt
& $py -m pip check
& $py -c "import torch; assert torch.cuda.is_available(); x=torch.ones((32,32),device='cuda'); print(torch.__version__, torch.cuda.get_device_name(), (x @ x)[0,0].item())"
```

The lock file includes RLGym and its public API, RocketSim, SB3, Gymnasium, NumPy, TensorBoard, and their dependencies. RLGym Rocket League 2.0.1 requires NumPy 1.x; keep the verified pins together. Each command should succeed before moving on. If the CUDA check fails, verify the driver and wheel in this environment. Use `--device cpu` to run without CUDA.

## Smoke test and train

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m unittest discover -s tests -v
& $py train.py --workers 2 --steps 384 --n-steps 64 --batch-size 64 --epochs 2 --checkpoint-steps 128
& $py train.py --workers 32 --steps 20000000
```

The final line starts the longer run. Use the printed run folder to evaluate or resume. The parent uses CUDA by default. SB3 may warn about using an MLP on GPU: the physics and reward run on the CPU, so an idle GPU between updates is normal. On this machine, 32 CUDA workers reached about 6,597 transitions/s in a short benchmark; use 28 or 24 if you want to leave more CPU capacity for other apps. The local run manifests and training logs are excluded from this public source snapshot.

| Default | Value | Purpose |
| --- | ---: | --- |
| Workers | 32 on this 32-thread CPU | One simulator per worker; learner uses CUDA by default |
| PPO rollout | 512 transitions per arena | 16,384 samples per update at 32 workers |
| Minibatch / epochs | 1,024 / 5 | 16 even minibatches per epoch at 32 workers |
| Learning rate | 0.0003 | Constant Adam learning rate; configurable |
| Gamma / GAE lambda | 0.995 / 0.97 | ~13 s discount horizon at 15 decisions/s, with multi-step advantage estimates |
| Clip / target KL / entropy | 0.20 / 0.03 / 0.012 | Limits update size and encourages exploration |
| Policy and value MLPs | Two 256-wide layers each | 92 floats in; 90 discrete controller actions |
| Action repeat | 8 physics ticks at 120 Hz | 15 decisions/s of simulated time |
| Starts | 65% kickoffs / 35% attack and defense drills | Active opponents from the first rollout |
| Episode limits | Goal, 12 s without a touch, or 45 s overall | Timeout observations remain available for value bootstrapping |

`--steps` is the aggregate number of additional **learner decisions**, rounded up to a complete rollout. It is independent of simulated physics ticks. Choose a minibatch size that divides `workers × n_steps`. Use `train.py --help` to see the available overrides.

## Checkpoints, comparisons, and logging

The setup verification already created a few short runs. Start your own run first and use its printed path when choosing a checkpoint for training.

```powershell
$py = '.\.venv\Scripts\python.exe'
$run = (Get-ChildItem .\runs -Directory |
  Where-Object { Test-Path (Join-Path $_.FullName 'latest.json') } |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName

# Evaluate three baselines across kickoff, attack and defense. Keep the seed fixed for comparisons.
& $py evaluate.py $run --episodes 24 --seed 71101

# Continue the policy and optimizer in a new run directory.
& $py train.py --resume $run --steps 10000000 --seed 43

# Optional next phase: 40% of episodes against a frozen version of that policy.
& $py train.py --resume $run --opponent-checkpoint $run --frozen-probability 0.4 --steps 10000000 --seed 44

& $py -m tensorboard.main --logdir .\runs --host 127.0.0.1 --port 6006
```

- `run.json`: hyperparameters, package versions, reward weights, run status, and measured end-to-end throughput. `metrics/progress.csv` and TensorBoard events include rolling episode stats.
- `ppo_*.zip` and `latest.json`: verified checkpoint ZIPs and the pointer to the newest one. The trainer saves after a completed update when it passes 500,000 transitions or 15 minutes since the last save, and at completion. It keeps older checkpoints. With Ctrl+C, let the current update finish before closing the terminal.
- Resume accepts the run folder, `latest.json`, or a specific numbered ZIP. It restores network and optimizer state and uses the new CLI configuration. Environments and RNG streams restart, so resume is not bit-for-bit continuation. Keep the action repeat and observation/action schema fixed; record the new seed. Use only checkpoints you generated and trust.
- `evaluation-*.json`: individual episode results plus goal, concession and timeout rates by opponent and scenario. Each seed is tested on both sides. Use `--opponent-checkpoint` to add a frozen baseline and `--scenario kickoff` to evaluate only kickoffs.

## Reward and development path

For scripted demonstrations, run `coaching.py CHECKPOINT`. It checks each teacher on matched starts before collecting successful examples and discards an imitation update if it regresses the checkpoint on the validation drills. The controls are scripted, not copied from a human replay. This preparation keeps the original observation and action spaces and does not increment PPO's lifetime step count.

Use `--scenario-weights 40 15 15 5 10 15` for kickoff, attack, defense, aerial, wall, and recovery practice, respectively. The six values are relative reset weights. The regular self-play options still apply. Pass `--coaching-baseline CHECKPOINT` to compare the final policy on held-out drills and full five-minute simulator games after a clean stop.

`--until-stopped --keep-awake --checkpoint-minutes 2` runs continuously on Windows, while requesting that Windows avoid automatic sleep for the training process. `--save-at-utc` adds a dated checkpoint and writes `scheduled-save.json` after the ZIP is verified. To stop at a rollout boundary, create `stop.requested` in the specific active run directory. The process then publishes the final checkpoint and closes its workers. Sudden power loss can discard work since the last checkpoint. The trainer does not relaunch after a reboot.

Goals and concessions are ±10. Individual touches receive a small bonus with a cooldown; they get a larger bonus when they add velocity toward the opponent's goal. A defensive touch can earn a save proxy by redirecting an already threatening ball away from the goal mouth. Two cars touching on the same decision makes attribution ambiguous, so the individual shot and save terms are skipped for that step. Shaping rewards improvement in useful goal-side positions and approach, with small bonuses for useful momentum and collecting boost without an unsafe detour. Standing still on a good spot does not accumulate positive positioning reward.

Start with the scripted mixture. Once the agent reliably contacts the ball and scores, compare checkpoints on held-out kickoffs and defense. Introduce frozen opponents gradually and check whether the concession rate falls without sacrificing scoring. Revisit the start-state mix or weights one at a time if a pattern repeats. A lower concession rate against these scripts is evidence of progress in the simulator. A Platinum 3 to Diamond claim needs offline full matches against credible benchmarks for that skill level and review of the actual play. A smoke run proves the pipeline, not playing strength.

Open [Rocket League RL.md](<Rocket League RL.md>) in Obsidian for the dashboard, field reference, and reusable run log.

[RLGym quick start](https://rlgym.org/Getting%20Started/quickstart/) · [Gymnasium AsyncVectorEnv](https://gymnasium.farama.org/api/vector/async_vector_env/) · [SB3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) · [SB3 VecEnv contract](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html) · [PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/) · [Rocket League Code of Conduct](https://www.rocketleague.com/code-of-conduct)

