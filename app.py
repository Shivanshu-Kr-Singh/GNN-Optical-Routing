"""
Interactive demo: GNN-based Routing & Wavelength Assignment (RWA).

Run locally:   streamlit run app.py
Deploy:        Streamlit Community Cloud (main file: app.py)
"""

import json
import os
import time

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from demo.plots import draw_comparison, draw_wavelength_grid
from demo.simulate import K_PATHS, NUM_WAVELENGTHS, load_policy, simulate_both

st.set_page_config(
    page_title="GNN Routing & Wavelength Assignment",
    page_icon="🔆",
    layout="wide",
)

RESULTS_DIR = "results"
TOPOLOGIES = {
    "NSFNET (training topology, 14 nodes)": "nsfnet",
    "COST239 (unseen topology, 11 nodes)": "cost239",
}
DEFAULTS = {"topology": "nsfnet", "load": 60, "num_requests": 400, "seed": 42}


# ──────────────────────────────────────────────────────────────────────────────
# Cached resources
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading trained GNN policy...")
def get_policy():
    return load_policy()


@st.cache_data(show_spinner=False, max_entries=16)
def run_comparison(topology: str, load: float, num_requests: int, seed: int):
    return simulate_both(topology, load, num_requests, seed, get_policy())


def label_path(topology, path) -> str:
    labels = getattr(topology, "node_labels", {})
    return " → ".join(str(labels.get(n, n)) for n in path)


def describe_decision(rec: dict, topology, step: int) -> str:
    if rec["blocked"][step]:
        return "**Blocked** (no candidate path has a free wavelength, or the agent declined)"
    path = label_path(topology, rec["path"][step])
    return (
        f"Path option **{rec['action'][step] + 1}** of {K_PATHS}: {path}  \n"
        f"Wavelength **λ{rec['wavelength'][step]}** (first-fit)"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────────────

st.title("🔆 GNN-Based Routing & Wavelength Assignment")
st.markdown(
    "Optical networks carry data over **fiber links**, each split into "
    f"**{NUM_WAVELENGTHS} wavelengths** (colors of light). When a connection "
    "request arrives, the network must pick a **route** and a **wavelength** "
    "that is free on *every* link of that route. If it can't, the request is "
    "**blocked**. This demo pits the classic **KSP-FF** heuristic against a "
    "**graph neural network trained with imitation learning + PPO**, on the "
    "same traffic."
)

tab_live, tab_bench, tab_how = st.tabs(
    ["▶ Live simulation", "📊 Benchmark results", "🧠 How it works"]
)

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar controls
# ──────────────────────────────────────────────────────────────────────────────

if "params" not in st.session_state:
    st.session_state["params"] = dict(DEFAULTS)

with st.sidebar:
    st.header("Scenario")
    with st.form("scenario"):
        topo_label = st.selectbox(
            "Network topology",
            list(TOPOLOGIES),
            index=list(TOPOLOGIES.values()).index(st.session_state["params"]["topology"]),
            help="The GNN was trained only on NSFNET. COST239 tests zero-shot transfer.",
        )
        load = st.slider(
            "Offered load (Erlangs)", 20, 120, st.session_state["params"]["load"], 10,
            help="Higher load means more simultaneous connections competing for wavelengths.",
        )
        num_requests = st.slider(
            "Number of requests", 100, 1000, st.session_state["params"]["num_requests"], 50,
        )
        seed = st.number_input(
            "Traffic seed", 0, 9999, st.session_state["params"]["seed"],
            help="Same seed means the same request sequence for both agents.",
        )
        submitted = st.form_submit_button("Run simulation", type="primary")

    if submitted:
        st.session_state["params"] = {
            "topology": TOPOLOGIES[topo_label],
            "load": load,
            "num_requests": num_requests,
            "seed": int(seed),
        }

    st.caption(
        f"Fixed settings: W={NUM_WAVELENGTHS} wavelengths per link, "
        f"K={K_PATHS} candidate paths per request."
    )

params = st.session_state["params"]

# ──────────────────────────────────────────────────────────────────────────────
# Live simulation tab
# ──────────────────────────────────────────────────────────────────────────────

with tab_live:
    with st.spinner("Simulating both agents on the same traffic..."):
        ksp, gnn = run_comparison(
            params["topology"], params["load"], params["num_requests"], params["seed"]
        )
    topology = ksp["topology"]
    n = params["num_requests"]

    ksp_bp, gnn_bp = ksp["blocking_probability"], gnn["blocking_probability"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("KSP-FF blocking", f"{ksp_bp:.1%}", f"{ksp['blocked_requests']}/{n} blocked",
              delta_color="off")
    c2.metric("GNN blocking", f"{gnn_bp:.1%}", f"{gnn['blocked_requests']}/{n} blocked",
              delta_color="off")
    diff = ksp["blocked_requests"] - gnn["blocked_requests"]
    c3.metric(
        "Requests saved by GNN", f"{diff:+d}",
        help="Blocked requests of KSP-FF minus blocked requests of the GNN on this trace.",
    )
    deviations = sum(gnn["deviated"])
    c4.metric(
        "GNN overrode first-fit", f"{deviations}/{n}",
        help="How often the GNN chose something other than the shortest path that still "
             "had a free wavelength (what KSP-FF would do in the same state).",
    )
    st.caption(
        "One short run is noisy. The averaged benchmark (10 runs × 2000 requests per "
        "point) is in the **Benchmark results** tab."
    )

    # ── Replay of individual decisions ────────────────────────────────────────
    st.subheader("Replay the network, request by request")
    slider_key = f"step_{params['topology']}_{params['load']}_{n}_{params['seed']}"
    step_1based = st.slider("Request number", 1, n, n, key=slider_key)
    play = st.button("▶ Play from the start", help="Animate the replay")

    figure_slot = st.empty()
    details_slot = st.empty()

    def render_frame(step: int):
        fig = draw_comparison(topology, ksp, gnn, step)
        figure_slot.pyplot(fig, clear_figure=True)
        plt.close(fig)
        labels = getattr(topology, "node_labels", {})
        with details_slot.container():
            st.markdown(
                f"**Request #{step + 1}:** "
                f"{labels.get(ksp['src'][step], ksp['src'][step])} → "
                f"{labels.get(ksp['dst'][step], ksp['dst'][step])}"
            )
            left, right = st.columns(2)
            left.markdown("**KSP-FF:** " + describe_decision(ksp, topology, step))
            right.markdown("**GNN:** " + describe_decision(gnn, topology, step))

    if play:
        stride = max(1, n // 60)
        for s in range(0, n, stride):
            render_frame(s)
            time.sleep(0.08)
        render_frame(n - 1)
    else:
        render_frame(step_1based - 1)

    # ── Cumulative blocking over time ────────────────────────────────────────
    st.subheader("Blocking probability as the simulation runs")
    chart_df = pd.DataFrame(
        {
            "KSP-FF": ksp["cum_blocking"],
            "GNN + PPO": gnn["cum_blocking"],
        },
        index=pd.RangeIndex(1, n + 1, name="request number"),
    )
    st.line_chart(chart_df, y_label="cumulative blocking probability")

    with st.expander("Show wavelength occupancy at the selected request"):
        step = (step_1based - 1)
        g1, g2 = st.columns(2)
        for col, rec, name in ((g1, ksp, "KSP-FF"), (g2, gnn, "GNN + PPO")):
            fig = draw_wavelength_grid(topology, rec["usage"][step], f"{name}: link × wavelength")
            col.pyplot(fig)
            plt.close(fig)
        st.caption(
            "Dark cell = wavelength in use on that link. A lightpath needs the *same* "
            "wavelength free on every link of its route (wavelength continuity)."
        )

# ──────────────────────────────────────────────────────────────────────────────
# Benchmark tab
# ──────────────────────────────────────────────────────────────────────────────

with tab_bench:
    st.subheader("Blocking probability vs. offered load (NSFNET, W=8)")
    results_path = os.path.join(RESULTS_DIR, "evaluation_results.json")
    if os.path.exists(results_path):
        with open(results_path) as f:
            res = json.load(f)
        cfg = res["config"]
        ksp_r, gnn_r = res["ksp_ff_nsfnet"], res["gnn_nsfnet"]
        table = pd.DataFrame(
            {
                "Load (Erlangs)": ksp_r["loads"],
                "KSP-FF": [f"{v:.2%}" for v in ksp_r["mean_blocking"]],
                "GNN + PPO": [f"{v:.2%}" for v in gnn_r["mean_blocking"]],
                "Std (KSP-FF)": [f"±{v:.2%}" for v in ksp_r["std_blocking"]],
                "Std (GNN)": [f"±{v:.2%}" for v in gnn_r["std_blocking"]],
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(
            f"Mean over {cfg['num_episodes']} episodes × {cfg['episode_length']} requests "
            "per load point. The GNN matches KSP-FF across the load range; differences "
            "are within one standard deviation."
        )

        gen = res["generalization"]
        st.subheader("Zero-shot generalization at 80 Erlangs")
        g_table = pd.DataFrame(
            {
                "Topology": ["NSFNET (trained on)", "COST239 (never seen)"],
                "KSP-FF": [f"{gen['nsfnet_80E']['ksp_bp']:.2%}", f"{gen['cost239_80E']['ksp_bp']:.2%}"],
                "GNN + PPO": [f"{gen['nsfnet_80E']['gnn_bp']:.2%}", f"{gen['cost239_80E']['gnn_bp']:.2%}"],
            }
        )
        st.dataframe(g_table, hide_index=True, width="stretch")
    else:
        st.info("Run `python3 evaluate.py` to generate benchmark results.")

    img_cols = st.columns(2)
    for col, name, caption in (
        (img_cols[0], "blocking_prob_vs_load.png", "Blocking probability vs. load"),
        (img_cols[1], "generalization_test.png", "NSFNET → COST239 transfer"),
    ):
        path = os.path.join(RESULTS_DIR, name)
        if os.path.exists(path):
            col.image(path, caption=caption)
    train_img = os.path.join(RESULTS_DIR, "training_curves.png")
    if os.path.exists(train_img):
        st.image(train_img, caption="PPO training curves")

# ──────────────────────────────────────────────────────────────────────────────
# How it works tab
# ──────────────────────────────────────────────────────────────────────────────

with tab_how:
    st.markdown(
        f"""
### The problem
Requests arrive as a Poisson process with exponential holding times. For each one the
agent chooses a **route** and a **wavelength**, subject to two hard constraints:

- **Wavelength continuity:** the same wavelength on every link of the path.
- **Clash constraint:** two active lightpaths on one link can't share a wavelength.

The goal is to minimize **blocking probability**, the fraction of rejected requests.

### The two agents
| | KSP-FF (baseline) | GNN + PPO (this project) |
|---|---|---|
| Candidate paths | {K_PATHS} shortest paths | same {K_PATHS} shortest paths |
| Path choice | first path with a free wavelength | learned policy scores each path |
| Wavelength | first-fit | first-fit |
| Sees network state? | only "is there a free wavelength" | per-link wavelength occupancy, via message passing |

### The model
1. A **3-layer GraphSAGE** encoder turns per-link wavelength occupancy and length into edge embeddings.
2. Embeddings are pooled along each candidate path and scored by a **policy head**.
3. Training: **imitation warm-start** from KSP-FF, then **PPO** with reward shaping and a load curriculum (20–120 Erlangs).

### Reading the demo honestly
At high load the network is simply full, so no policy can do much better than first-fit.
The GNN matches the heuristic and transfers to an unseen topology without retraining.
Source code and training notes are in the
[GitHub repository](https://github.com/Shivanshu-Kr-Singh/GNN-Optical-Routing).
"""
    )
