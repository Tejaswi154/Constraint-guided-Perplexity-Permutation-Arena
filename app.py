import time
import pandas as pd
import streamlit as st

from scorer import PerplexityScorer
from validator import is_valid_permutation
from solvers import (
    greedy_search,
    beam_search,
    local_search,
    simulated_annealing,
    ngram_search,
    hybrid_sa_search,
)

# ---------------------------------------------------------
# 1. Page Config & Cached Model Loader
# ---------------------------------------------------------

st.set_page_config(
    page_title="Perplexity Permutation Arena",
    page_icon="🧩",
    layout="wide",
)

@st.cache_resource(show_spinner="Loading GPT-2 onto GPU...")
def load_scorer():
    return PerplexityScorer()
PUZZLES = {
    "Puzzle 0 (10 words)": "advent chimney elf family fireplace gingerbread mistletoe ornament reindeer scrooge",
    "Puzzle 1 (20 words)": "advent chimney elf family fireplace gingerbread mistletoe ornament reindeer scrooge and bake drive give jump laugh night sleep the walk",
    "Puzzle 2 (20 words)": "beard carol cheer chimney decorations gifts grinch holiday holly jingle magi naughty nice nutcracker ornament polar sleigh stocking workshop yuletide",
    "Puzzle 3 (30 words)": "and beard carol cheer cheer chimney decorations eat gifts grinch holiday holly is jingle magi naughty nice nutcracker of ornament polar relax sing sleigh stocking the unwrap visit workshop yuletide",
    "Puzzle 4 (50 words)": "and angel as believe bow candle candy card chocolate cookie doll dream eggnog fireplace from fruitcake game greeting have hohoho hope in it joy kaggle merry milk night not of paper peace peppermint poinsettia puzzle season snowglobe star that the to toy we wish with wonder workshop wrapping wreath you",
    "Puzzle 5 (100 words)": "advent and and and and angel as bake beard believe bow candle candy card carol cheer cheer cheer chimney chimney chocolate cookie decorations doll dream drive eat eggnog elf family fireplace fireplace from fruitcake game gifts gingerbread greeting grinch have hohoho holiday holly hope in is it jingle joy jump kaggle laugh magi merry milk mistletoe naughty nice night night not nutcracker of of ornament ornament paper peace peppermint poinsettia polar puzzle reindeer relax scrooge season sing sleep sleigh snowglobe star stocking that the the the to toy unwrap visit walk we wish with wonder workshop workshop wrapping wreath you yuletide",
}

ALGORITHMS = {
    "Greedy": lambda w, s: greedy_search(w, s),
    "Beam (k=3)": lambda w, s: beam_search(w, s, k=3),
    "Local Search": lambda w, s: local_search(w, s),
    "Simulated Annealing": lambda w, s: simulated_annealing(w, s),
    "Bigram (n=2)": lambda w, s: ngram_search(w, s, n=2),
    "Trigram (n=3)": lambda w, s: ngram_search(w, s, n=3),
    "Hybrid Warm-Start SA": lambda w, s: hybrid_sa_search(w, s),
}
# ---------------------------------------------------------
# 2. UI Header & Sidebar Controls
# ---------------------------------------------------------
st.title("🧩 Constraint-Guided Perplexity Permutation Arena")
st.caption("Benchmark combinatorial search algorithms on GPT-2 perplexity minimization.")
with st.sidebar:
    st.header("Configuration")
    mode = st.radio("Input Source", ["Preset Puzzles", "Custom Words"])
    if mode == "Preset Puzzles":
        puzzle_name = st.selectbox("Choose Puzzle", list(PUZZLES.keys()))
        raw_text = PUZZLES[puzzle_name]
    else:
        puzzle_name = "Custom Input"
        raw_text = st.text_area(
            "Enter space-separated words:",
            value="cat sat the on mat",
            height=120,
        )
    selected_algos = st.multiselect(
        "Select Algorithms",
        options=list(ALGORITHMS.keys()),
        default=["Greedy", "Local Search", "Trigram (n=3)", "Hybrid Warm-Start SA"],
    )
run_btn = st.button("Run Benchmark", type="primary", use_container_width=True)
# ---------------------------------------------------------
# 3. Benchmark Execution
# ---------------------------------------------------------
if run_btn:
    words = raw_text.split()
    if len(words) < 2:
        st.error("Please enter at least 2 words.")
        st.stop()
    if not selected_algos:
        st.warning("Select at least one algorithm from the sidebar.")
        st.stop()
    scorer=load_scorer()
    results = []
    progress = st.progress(0, text="Starting benchmark...")
    for idx, name in enumerate(selected_algos):
        progress.progress(idx / len(selected_algos), text=f"Running {name}...")
        # Reset Counters and cache cleanly for fair comparison per each algorithm
        scorer.cache.clear()
        scorer.calls = 0
        scorer.cache_hits = 0

        start = time.perf_counter()
        order, ppl = ALGORITHMS[name](words, scorer)
        elapsed = time.perf_counter() - start

        valid = is_valid_permutation(words, order)
        results.append({
            "Algorithm": name,
            "Perplexity": round(float(ppl), 2),
            "Valid": valid,
            "Calls": scorer.calls,
            "Cache Hits": scorer.cache_hits,
            "Time (s)": round(elapsed, 2),
            "Order": " ".join(order),
        })

    progress.empty()
    df = pd.DataFrame(results).sort_values("Perplexity").reset_index(drop=True)
    winner = df.iloc[0]
    # Top summary metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best Algorithm", winner["Algorithm"])
    col2.metric("Lowest Perplexity", f"{winner['Perplexity']:.2f}")
    col3.metric("Model Calls", f"{int(winner['Calls']):,}")
    col4.metric("Time Taken", f"{winner['Time (s)']:.2f}s")

    # Comparison Table
    st.subheader("Benchmark Comparison")
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Charts
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Perplexity (Lower is Better)")
        st.bar_chart(df.set_index("Algorithm")["Perplexity"])
    with c2:
        st.subheader("Model Calls (Lower is Faster)")
        st.bar_chart(df.set_index("Algorithm")["Calls"])

    # CSV Export
    st.download_button(
        label="Download Results as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=f"benchmark_{puzzle_name.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )