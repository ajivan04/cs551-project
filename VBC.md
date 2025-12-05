# ER Resource Allocation RL: Emergency Room Optimization

## Overview

This project uses Reinforcement Learning to optimize Emergency Room (ER) operations by intelligently allocating limited resources (staff, beds, equipment, budget) to maximize patient outcomes while minimizing costs. The agent learns to prioritize patients, order labs, assign staff, and allocate medical equipment in a simulated 2-week ER environment using MIMIC-IV dataset patterns.

## Key Features

- **ER Simulation Environment**: Realistic ER with resource constraints (staff, beds, equipment, budget)
- **Patient Queue Management**: Walk-in vs ambulance arrivals with severity-based prioritization
- **Dynamic Resource Allocation**: Assign nurses, doctors, beds, MRI/CT/X-ray/ECG equipment
- **Lab Ordering & Prioritization**: Decide which tests to order and when
- **RL Agents**: Support for DQN, PPO, and A2C algorithms
- **Dual Optimization**: Maximize patient health outcomes while minimizing resource costs
- **MIMIC-IV Integration Ready**: Designed to work with real ICU/ER data

## Project Structure

```
.
├── main.py                      # Main orchestration script
├── src/
│   ├── data/
│   │   └── patient_generator.py # Simulated ER patient arrivals
│   ├── environment/
│   │   └── er_env.py           # ER simulation with resource constraints
│   ├── agents/
│   │   └── rl_agent.py         # RL agent training logic
│   └── utils/
│       ├── metrics.py          # Evaluation metrics
│       └── visualization.py    # Plotting and analysis
├── experiments/                 # Saved models and results
└── pyproject.toml              # Dependencies
```

# ER Resource Allocation RL - Quick Start

```bash
# Install dependencies
pip install -e .

# Run quick test
python main.py --quick

# Run full training
python main.py --algorithm ppo --timesteps 200000

# View training progress
tensorboard --logdir experiments/logs
```

## Current vs. Planned Implementation

### Current

- Basic patient generator (being enhanced for ER)
- RL training infrastructure (PPO, DQN, A2C)
- Evaluation metrics and visualization

### Planned

- [ ] Enhance patient generator with ER arrivals (walk-in vs ambulance)
- [ ] Redesign environment with resource constraints
- [ ] Implement patient queue management
- [ ] Add ER-specific action space (prioritization, lab ordering)
- [ ] Integrate MIMIC-IV data loader
- [ ] Implement new reward function: `(outcome × 10) - (cost × 2)`
