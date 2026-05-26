# CarOS-A2X Theory Simulator (Proof of Concept)

This is a lightweight Monte Carlo simulator to test the *directional validity* of your CarOS-A2X theory.

It models the equation-level ideas from Section VI of the paper:
- `Composite training loss`: trajectory, confidence, privileged, diversity, and safety terms.
- `Hybrid planner fallback`: covariance-triggered recovery when uncertainty, OOD, or hazard conditions are present.
- `Agentic mission layer`: mission success as `P(SuperPilot Completion) x P(Multi-LLM Replanning Success)`.
- `Probabilistic CAN fidelity`: 11,000-message translation model with a 99.97% target fidelity.

## Files
- `simulate_caros.py`: main simulator.
- `run_benchmark.sh`: repeats simulation across seeds and reports average gains/std-dev.

## Run
```bash
cd /mnt/chromeos/MyFiles/Downloads/caros_sim
python3 simulate_caros.py --episodes 50000 --seed 7
```

## Multi-run benchmark
```bash
cd /mnt/chromeos/MyFiles/Downloads/caros_sim
./run_benchmark.sh 15000 12
```

## Ablation study (Table-7 style)
```bash
cd /mnt/chromeos/MyFiles/Downloads/caros_sim
python3 run_ablation.py --episodes 120000 --runs 12 --seed 500
```

## Generate episode-level dataset (thousands+ rows)
```bash
cd /mnt/chromeos/MyFiles/Downloads/caros_sim
python3 generate_episode_dataset.py --episodes 10000 --runs 12 --seed 500 --out results/episode_level_dataset.csv
```

Row count formula:
- `rows = 8 configs x runs x episodes`
- Example above creates `8 x 12 x 10000 = 960000` data rows.

## Current observed results (example)
From one 500k-episode run:
- Baseline interventions: `0.78 / 1k mi`
- CarOS interventions: `0.33 / 1k mi`
- Intervention reduction: `57.54%`
- Mission success gain: `+10.10 points`
- Unprotected left-turn gain: `+4.90 points`
- Planner trigger rate: reported per run in the simulator output
- Composite loss: reported per run in the simulator output
- CAN fidelity: reported per run in the simulator output

From 12-run aggregate (120k each):
- Avg intervention reduction: `52.74%` (std `10.48`)
- Avg mission gain: `+10.00` points (std `0.19`)
- Avg left-turn gain: `+5.03` points (std `0.29`)
- Planner-trigger, composite-loss, mission-probability, and CAN-fidelity aggregates are now included in `run_ablation.py`

## Important scientific note
This is not a real-vehicle validation and not a replacement for CARLA/Isaac/nuPlan closed-loop testing. It is a hypothesis-checking simulator to verify that your architecture assumptions can produce the claimed trend.

## Next extension for stronger evidence
- Replace synthetic scenario dynamics with CARLA/nuPlan trajectories.
- Connect ROS 2 planner node behavior and latency budgets.
- Add confidence-interval testing and ablation studies (disable one module at a time).
- Keep the simulator equations aligned with Section VI whenever the paper changes.
