# Rocket League RL: dashboard and run files

A short guide to the files a run writes and the local dashboard that reads them. See [README.md](README.md) for installation, training and evaluation.

## How the parts fit

| File | Job |
| --- | --- |
| `arena.py` | One headless 1v1 RocketSim arena: observations, actions, scenarios and scripted opponents |
| `vector_env.py` | Runs many arenas in worker processes and hands one batch to Stable-Baselines3 |
| `reward.py` | Goal, touch, save and positioning rewards |
| `train.py` | PPO training, checkpoints and resume |
| `evaluate.py` | Fixed-seed tests against scripted or frozen opponents |
| `coaching.py` | Scripted demonstrations with a check that rejects updates that make the policy worse |
| `run_io.py` | Run folders, JSON files and verified checkpoint ZIPs |
| `monitor_run.py`, `dashboard/` | Read-only local dashboard and replay page |

## Files in a run folder

Each run gets its own folder under `runs/`. The folder is not included in this repository.

| File | Contents |
| --- | --- |
| `run.json` | Settings, package versions, reward weights, status and measured speed |
| `metrics/progress.csv` | Training statistics over time |
| `ppo_*.zip` | Numbered checkpoints |
| `latest.json` | Name and step count of the newest verified checkpoint |
| `evaluation-*.json` | Result of every test episode, grouped by opponent and starting situation |
| `gameplay.json` | Recorded clips for the replay page, when they have been captured |

## Dashboard

The dashboard needs an existing run folder and a launch record, a small JSON file that describes the training process:

| Field | Meaning |
| --- | --- |
| `pid` | Process ID of the trainer |
| `launched` | Start time in ISO 8601 format, with a time zone |
| `steps` | Requested number of additional decisions |
| `workers` | Number of simulator workers |
| `stdout` | Path to the trainer's saved output. Its first line must be the `Run: ...` line that `train.py` prints |

`train.py` does not write this record, so create it when you launch training with its output sent to a file. Then run:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py monitor_run.py .\runs\YOUR_RUN --job .\path\to\launch.json --port 8765
```

Open `http://127.0.0.1:8765/`. The server listens only on this computer. It refuses to start if the launch record belongs to a different run. When training finishes, it starts the evaluation suite on the CPU and writes a note to `Training Logs/`.

## Fields worth watching

| Column in `progress.csv` | Meaning |
| --- | --- |
| `time/total_timesteps` | Learner decisions so far |
| `time/fps` | Decisions per second |
| `rollout/ep_rew_mean` | Mean episode reward, including shaping |
| `soccar/scored_mean` | Share of recent episodes that ended in a goal |
| `soccar/conceded_mean` | Share that ended in a goal against |
| `soccar/timeout_mean` | Share that ended without a goal |
| `soccar/touches_mean` | Mean ball touches per episode |
| `soccar/save_proxies_mean` | Mean number of touches that redirected a predicted low shot |

A higher reward alone does not show better play, because shaping is part of it. Compare checkpoints with the same evaluation seed and look at goals for, goals against and timeouts. These results come from the simulator against fixed opponents. They do not measure a Rocket League rank.

## Run log template

```markdown
## YYYY-MM-DD: short name

- Run folder:
- Resumed from:
- Steps, workers and device:
- What changed from the last run:
- Evaluation file and seed:
- Goals for / against / timeouts:
- What I saw in the replay:
- Next change to try:
```
