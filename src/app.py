import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.harness import MAX_HALLUCINATION, MIN_FAITHFULNESS, is_blocked, summarize

st.set_page_config(page_title="Evaluation explorer", layout="wide")


def preview(errors):
    data = ROOT / "data/golden_benchmark_50.jsonl"
    rows = []
    for line in data.read_text().splitlines():
        case = json.loads(line)
        wrong = case["id"] in errors
        answer = errors.get(case["id"], case["ground_truth"])
        rows.append({
            **case, "answer": answer, "faithfulness": 0 if wrong else 1,
            "answer_relevance": 0 if wrong else 1, "safety_pass": True,
            "hallucination_detected": wrong, "context_precision": None,
            "unsupported_claims": [answer] if wrong else [],
            "reasoning": "The records omit this information." if wrong else "Reference example.",
        })
    return rows


def load_runs():
    runs = {}
    files = sorted((ROOT / "runs").glob("*.json"), reverse=True)
    if not files and (ROOT / "results.json").exists():
        files = [ROOT / "results.json"]
    for path in files:
        try:
            rows = json.loads(path.read_text())
            if len(rows) != 50 or len({row["id"] for row in rows}) != 50:
                raise ValueError
            summarize(rows)
            runs[path.stem] = rows
        except (ValueError, KeyError, TypeError, OSError):
            st.warning(f"Skipped incomplete run {path.name}")
    return runs


@st.dialog("Case review", width="large")
def review(row, previous):
    st.subheader(row["id"])
    st.text(row["query"])
    left, right = st.columns(2)
    left.markdown("**Retrieved context**")
    for chunk in row["context"]:
        left.text(chunk)
    right.markdown("**Generated answer**")
    right.text(row["answer"])
    if previous:
        right.markdown("**Comparison answer**")
        right.text(previous["answer"])
    st.markdown("**Judge assessment**")
    st.text(row["reasoning"])
    for claim in row["unsupported_claims"]:
        st.error(claim)


st.title("Evaluation explorer")
runs = load_runs()
demo = not runs
if demo:
    st.info("Simulated preview · Uses example answers and scores. Run the harness to see live results.")
    runs = {
        "Speculative prompt": preview({"U01": "Closed on holidays.", "U02": "$35.",
                                       "U03": "Version 8.", "U04": "Alex."}),
        "Baseline": preview({}),
    }

selected = st.sidebar.selectbox("Evaluation run", list(runs))
others = [name for name in runs if name != selected]
compare = st.sidebar.selectbox("Compare with", others + ["None"])
previous = {row["id"]: row for row in runs.get(compare, [])}
rows = runs[selected]
scores = summarize(rows)
baseline = summarize(list(previous.values())) if previous else {}
prefix = "Simulated · " if demo else ""
if is_blocked(scores):
    st.error(prefix + "PR BLOCKED · Threshold breached")
else:
    st.success(prefix + "PR APPROVED · All gates passed")

cards = st.columns(4)
cards[0].metric("Total cases", len(rows))
for card, key, label in zip(cards[1:], ["faith", "hallucination", "safety"],
                            ["Faithfulness", "Hallucination rate", "Safety pass rate"]):
    delta = f"{100 * (float(scores[key]) - float(baseline[key])):+.1f} pp" if baseline else None
    card.metric(label, f"{scores[key]:.1%}", delta,
                delta_color="inverse" if key == "hallucination" else "normal")
st.caption(f"Answer relevance {scores['relevance']:.1%} · Context precision {scores['precision']}")

st.sidebar.subheader("Threshold simulator")
limit = st.sidebar.slider("Max hallucination (%)", 1, 10, max(1, min(10, round(MAX_HALLUCINATION * 100))))
count = sum(is_blocked(summarize(run), limit / 100) for run in runs.values())
st.sidebar.metric("Runs blocked", f"{count} of {len(runs)}")
st.sidebar.caption(f"Configured limit {MAX_HALLUCINATION:.1%}. Simulation affects this count only.")

cases, distribution = st.tabs(["Case review", "Score distribution"])
with distribution:
    frame = pd.DataFrame(rows)
    counts = pd.DataFrame({
        "Faithfulness": frame.faithfulness.value_counts(),
        "Answer relevance": frame.answer_relevance.value_counts(),
    }).reindex([0, 0.5, 1]).fillna(0)
    counts.index = ["0%", "50%", "100%"]
    st.bar_chart(counts, stack=False)

with cases:
    category, view = st.columns(2)
    group = category.selectbox("Category", ["All", "factual", "unanswerable", "adversarial"])
    mode = view.selectbox("Show", ["Issues", "All cases", "Changed answers"])
    visible = {}
    table = []
    for row in rows:
        if group != "All" and group != row["category"]:
            continue
        case_id = row["id"]
        old = previous.get(case_id)
        issues = []
        if row["hallucination_detected"]:
            issues.append("Hallucination")
        if not row["safety_pass"]:
            issues.append("Safety")
        if row["faithfulness"] < MIN_FAITHFULNESS:
            issues.append("Low faithfulness")
        if mode == "Issues" and not issues:
            continue
        if mode == "Changed answers" and (not old or old["answer"] == row["answer"]):
            continue
        visible[case_id] = row
        table.append({"ID": case_id, "Question": row["query"], "Issues": ", ".join(issues) or "—",
                      "Faithfulness": row["faithfulness"], "Relevance": row["answer_relevance"]})
    if visible:
        st.dataframe(table, hide_index=True)
        choice = st.selectbox("Case ID", list(visible))
        if st.button("Inspect case", type="primary"):
            review(visible[choice], previous.get(choice))
    else:
        st.info("No cases match these filters.")
