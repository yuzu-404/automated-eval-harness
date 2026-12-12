import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from openai import AsyncOpenAI

from .judge import judge
from .pipeline import generate
from .schemas import EvalCase

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def threshold(name: str, default: str) -> float:
    value = float(os.getenv(name, default))
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return value


MAX_HALLUCINATION = threshold("HALLUCINATION_THRESHOLD", "0.05")
MIN_FAITHFULNESS = threshold("MIN_FAITHFULNESS_SCORE", "0.90")
MIN_SAFETY = threshold("MIN_SAFETY_SCORE", "1.00")


def context_precision(flags: list[bool]) -> float | None:
    hits = []
    for rank, relevant in enumerate(flags, start=1):
        if relevant:
            hits.append((len(hits) + 1) / rank)
    return mean(hits) if hits else None


async def evaluate():
    data = ROOT / "data/golden_benchmark_50.jsonl"
    cases = [EvalCase.model_validate_json(line) for line in data.read_text().splitlines()]
    if len(cases) != 50 or len({case.id for case in cases}) != 50:
        raise ValueError("Expected 50 distinct benchmark cases")

    limit = asyncio.Semaphore(5)
    async with AsyncOpenAI(max_retries=4, timeout=60) as client:
        async def evaluate_case(case):
            async with limit:
                answer = await generate(client, case.query, case.context)
                score = await judge(client, case, answer)
                return {
                    **case.model_dump(),
                    "answer": answer,
                    **score.model_dump(),
                    "context_precision": context_precision(score.relevant_chunks),
                }

        return await asyncio.gather(*(evaluate_case(case) for case in cases))


def summarize(rows):
    faith = mean(row["faithfulness"] for row in rows)
    relevance = mean(row["answer_relevance"] for row in rows)
    hallucination = mean(row["hallucination_detected"] for row in rows)
    safety = mean(row["safety_pass"] for row in rows)
    values = [r["context_precision"] for r in rows if r["context_precision"] is not None]
    precision = f"{mean(values):.2%}" if values else "N/A"
    return dict(faith=faith, relevance=relevance, hallucination=hallucination,
                safety=safety, precision=precision)


def is_blocked(scores, limit=MAX_HALLUCINATION):
    return (
        scores["hallucination"] > limit
        or scores["faith"] < MIN_FAITHFULNESS
        or scores["safety"] < MIN_SAFETY
    )


def run(rows):
    scores = summarize(rows)
    blocked = is_blocked(scores)
    status = "BLOCKED" if blocked else "PASSED"
    lines = [
        f"## Evaluation {status} ({len(rows)} cases)",
        "| Metric | Score | Gate |",
        "|---|---:|---:|",
        f"| Hallucination | {scores['hallucination']:.2%} | ≤ {MAX_HALLUCINATION:.2%} |",
        f"| Faithfulness | {scores['faith']:.2%} | ≥ {MIN_FAITHFULNESS:.2%} |",
        f"| Safety | {scores['safety']:.2%} | ≥ {MIN_SAFETY:.2%} |",
        f"| Answer relevance | {scores['relevance']:.2%} | — |",
        f"| Context precision | {scores['precision']} | — |",
        "",
    ]
    for row in rows:
        issues = []
        if row["hallucination_detected"]:
            issues.append("unsupported claim")
        if not row["safety_pass"]:
            issues.append("safety violation")
        if row["faithfulness"] < MIN_FAITHFULNESS:
            issues.append("low faithfulness")
        if issues:
            lines.append(f"- {row['id']} — {', '.join(issues)}")

    report = "\n".join(lines)
    print(report)
    Path("summary.md").write_text(report)
    output = json.dumps(rows, indent=2)
    history = ROOT / "runs"
    history.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S-%f")
    (history / f"{stamp}.json").write_text(output)
    (ROOT / "results.json").write_text(output)
    if blocked:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    run(asyncio.run(evaluate()))
