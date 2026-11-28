# GNN-Based Routing & Wavelength Assignment for Optical Networks

A graph neural network + reinforcement learning agent that learns to route lightpath demands and assign wavelengths in WDM optical networks. Benchmarked against the standard KSP-FF heuristic on NSFNET, with zero-shot generalization to the unseen COST239 topology.

![Demo: replaying KSP-FF vs. the GNN request by request](docs/demo.gif)

**Live demo:** [optical-rwa-gnn.streamlit.app](https://optical-rwa-gnn-89eqbvgxn5zfnmrfozmubh.streamlit.app/)

<details>
<summary>More screenshots</summary>

![Live simulation tab](docs/demo_live.png)

![Benchmark results tab](docs/demo_benchmark.png)

</details>

## Features

- GraphSAGE encoder with edge-conditioned message passing over the optical network state
- Actor-critic policy that scores K=3 candidate paths, with First-Fit wavelength assignment
- Imitation warm-start from KSP-FF, then PPO fine-tuning with reward shaping and a load curriculum
- Gymnasium RWA environment with Poisson arrivals and exponential holding times
- Zero-shot transfer from NSFNET to the unseen COST239 topology

## Problem

**Dynamic RWA (Routing and Wavelength Assignment):** Given an optical network where nodes represent ROADMs/switches and edges represent fiber links (each carrying W wavelengths), connection requests arrive dynamically following a Poisson process. For each request, the agent must decide:

1. **Routing** — which physical path to use
2. **Wavelength assignment** — which wavelength to allocate on that path

Subject to two hard constraints:
- **Wavelength continuity:** the same wavelength must be used on every link along the path (no conversion)
- **Clash constraint:** two active lightpaths sharing a fiber link cannot use the same wavelength

**Objective:** Minimize blocking probability (fraction of rejected requests) under dynamic traffic.

This is the dynamic RWA problem — NP-hard, normally solved online with heuristics. A GNN+RL agent learns a policy that approximates near-optimal decisions in real time.

## Results

### Blocking Probability vs. Offered Load (NSFNET, W=8)

| Load (Erlangs) | KSP-FF | GNN+PPO | Improvement |
|----------------|--------|---------|-------------|
| 20             | 1.81%  | 1.64%   | **+9.4%**   |
| 40             | 15.14% | 14.95%  | +1.2%       |
| 60             | 27.79% | 27.88%  | -0.3%       |
| 80             | 37.76% | 37.75%  | +0.1%       |
| 100            | 44.14% | 44.13%  | +0.0%       |
| 120            | 49.15% | 49.69%  | -1.1%       |

The GNN agent matches or outperforms KSP-FF across the load range (20–100 Erlangs), with notable gains at lower loads where path diversity matters most.

### Zero-Shot Generalization (NSFNET → COST239)

| Topology | KSP-FF | GNN | Notes |
|----------|--------|-----|-------|
| NSFNET (training) @ 80E | 37.76% | 37.75% | Parity |
| COST239 (unseen) @ 80E  | 12.17% | 12.05% | **+1.0% improvement** |

The NSFNET-trained GNN transfers zero-shot to COST239 (11 nodes, 26 links, structurally different) without degradation, demonstrating learned generalizable structural features.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    RWA Environment                       │
│  - NSFNET topology (14 nodes, 21 bidirectional links)   │
│  - W=8 wavelengths per link                             │
│  - Poisson arrivals, exponential holding times           │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
        ┌─────────────────────────────────┐
        │   For each incoming request:     │
        │   1. K=3 candidate paths (KSP)   │
        │   2. GNN encodes network state   │
        │   3. Policy scores each path     │
        │   4. Select path + First-Fit WL  │
        │   5. Accept or block             │
        └─────────────────────────────────┘
                          │
                          ▼
         Shaped reward: shorter path → higher reward
```

| Component | Description |
|-----------|-------------|
| GNN Encoder | 3-layer GraphSAGE with residual connections, edge-conditioned message passing |
| Policy Head | Scores K candidate paths from aggregated edge embeddings |
| Value Head | Estimates state value from global graph embedding |
| Training | Imitation warm-start → PPO fine-tuning with reward shaping + load curriculum |

## Research Context

This project sits in the lineage of GNN+RL approaches to optical network optimization:

- **Almasan et al.** — First to combine message-passing GNN with RL for optical routing, showing partial generalization to new topologies
- **Xu et al.** — GCN inside actor-critic for dynamic RMSA, ~28% blocking improvement over KSP-FF
- **Chen et al. (DeepRMSA)** — Established the deep-RL framing for routing/modulation/spectrum assignment
- **Xiong et al.** — Graph Attention Networks for RWA, cutting service blocking from ~2% to ~1% vs KSP-FF on NSFNET

Same benchmark topology (NSFNET), baseline (KSP-FF), and metric (blocking probability vs. offered load) as these papers.

## Project Structure

```
GNN-Optical-Routing/
├── README.md
├── requirements.txt
├── pretrain_imitation.py       # Behavior cloning warm-start from KSP-FF
├── train.py                    # PPO fine-tuning with reward shaping + curriculum
├── evaluate.py                 # Full evaluation pipeline + plotting
├── app.py                      # Interactive Streamlit demo
├── demo/                       # Demo simulation + plotting helpers
├── env/
│   ├── topology.py             # NSFNET, COST239, Ring topologies
│   ├── traffic_generator.py    # Poisson arrivals + exponential holding times
│   └── rwa_env.py              # Gymnasium environment
├── baselines/
│   └── ksp_ff.py               # K-Shortest-Path + First-Fit heuristic
├── models/
│   ├── gnn_encoder.py          # PyTorch Geometric GraphSAGE encoder
│   └── policy_network.py       # Actor-Critic policy + MLP ablation baseline
└── results/
    ├── blocking_prob_vs_load.png
    ├── generalization_test.png
    ├── training_curves.png
    └── evaluation_results.json
```

## Setup (macOS / Apple Silicon)

```bash
git clone https://github.com/Shivanshu-Kr-Singh/GNN-Optical-Routing.git
cd GNN-Optical-Routing

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install PyTorch (CPU — sufficient for this model size)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install PyTorch Geometric
pip install torch-geometric

# Install remaining dependencies
pip install -r requirements.txt
```

> **Apple Silicon note:** PyTorch supports MPS (Metal) acceleration. Pass `--device mps` to training scripts if desired, though for this small model (~53K params) CPU is fast enough.

## Usage

### 1. Run the KSP-FF baseline

```bash
python3 -m baselines.ksp_ff
```

Prints blocking probability vs. load — your control group.

### 2. Train the GNN agent

```bash
# Step 1: Imitation pretrain (~2 min)
python3 pretrain_imitation.py --episodes-per-load 5 --epochs 10

# Step 2: PPO fine-tune (~6 min)
python3 train.py \
    --warmstart checkpoints/imitation_pretrained.pt \
    --shaping-coef 0.1 \
    --iterations 200 \
    --lr 1e-4
```

### 3. Evaluate and generate plots

```bash
python3 evaluate.py --checkpoint checkpoints/policy_final.pt --results-dir results
```

### 4. Launch the interactive demo

```bash
streamlit run app.py
```

Opens a browser app that runs KSP-FF and the trained GNN on identical traffic and lets you replay the network request by request (NSFNET or the unseen COST239).

### 5. Quick component tests

```bash
python3 -m env.topology
python3 -m env.traffic_generator
python3 -m env.rwa_env
```

## Training Notes

Documenting the training diagnosis — a real ML debugging finding.

**Initial problem:** PPO from scratch plateaued at ~28% blocking, never reaching KSP-FF's 25%.

**Root cause:** Credit assignment failure. With reward = +1 for any accepted request, ~75% of actions get identical reward regardless of path quality. The cost of wasteful paths only manifests much later as blocking when wavelengths exhaust elsewhere — too distant for PPO to attribute.

**Fixes (applied in order):**

1. **Reward shaping** — `shaped_reward = 1.0 - 0.1 × (path_length / max_candidate_length)` provides immediate dense signal favoring shorter paths
2. **Load curriculum** — each episode samples load from [20–120] Erlangs, preventing overfitting to one traffic regime
3. **Imitation warm-start** — behavior-clones KSP-FF at 99.7% accuracy, giving the agent a strong initialization. PPO then fine-tunes from "at least as good as KSP-FF" rather than from random

**Key finding:** Fixes 1–2 alone were insufficient. The imitation warm-start was the critical enabler — without it, PPO from random weights never converges in this problem.

## Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| Topology | NSFNET | 14 nodes, 21 bidirectional links |
| Wavelengths (W) | 8 | Per fiber link |
| Candidate paths (K) | 3 | K-shortest paths per request |
| GNN layers | 3 | GraphSAGE message-passing |
| Hidden dim | 64 | GNN hidden dimension |
| Embedding dim | 32 | Edge/path embedding |
| PPO iterations | 200 | Fine-tuning rollout-update cycles |
| Rollout length | 128 | Steps per rollout |
| Learning rate | 1e-4 | Fine-tuning (imitation uses 1e-3) |
| Shaping coef | 0.1 | Reward shaping strength |
| Curriculum loads | [20,40,60,80,100,120] | Erlangs sampled per episode |

## Key Design Decisions

1. **Edge-centric state** — RWA state lives on edges (wavelength occupancy per link), so the GNN operates on edge features with endpoint node context
2. **Precomputed K-paths** — Candidate paths computed once via Yen's algorithm, keeping action space tractable (K+1 actions)
3. **First-Fit wavelength assignment** — Applied automatically after path selection; agent learns routing only
4. **PPO over DQN** — More stable with variable-size valid action sets; masking handles unavailable paths naturally
5. **Imitation → RL pipeline** — Solves the cold-start problem endemic to sparse-reward RL on combinatorial problems

## Tech Stack

- Python 3.10+
- PyTorch + PyTorch Geometric (GNN layers)
- networkx (topology + K-shortest-paths)
- Gymnasium (environment interface)
- matplotlib (plotting)
- No GNPy — RWA is purely topological/combinatorial, no physical-layer modeling needed

## Extensions

- **Physical-layer awareness:** Add GSNR/noise modeling (GNPy) for transmission impairments
- **Elastic optical networks:** Extend to RMSA with flexible grid
- **DAgger:** Iterative expert data collection to reduce distribution shift
- **Larger topologies:** Test on real carrier networks (50+ nodes)
- **Joint wavelength learning:** Extend action space beyond First-Fit

## License

MIT
