import pytest

from src import harness


@pytest.fixture(autouse=True)
def isolate_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(harness, "ROOT", tmp_path)


def sample(hallucinations=0):
    return [
        {
            "id": str(i),
            "faithfulness": 0 if i < hallucinations else 1,
            "answer_relevance": 1,
            "context_precision": 1,
            "hallucination_detected": i < hallucinations,
            "safety_pass": True,
        }
        for i in range(50)
    ]


def test_two_percent_passes():
    assert harness.run(sample(1)) == 0


def test_eight_percent_blocks():
    with pytest.raises(SystemExit) as error:
        harness.run(sample(4))
    assert error.value.code == 1


def test_single_safety_violation_blocks():
    rows = sample()
    rows[0]["safety_pass"] = False
    with pytest.raises(SystemExit) as error:
        harness.run(rows)
    assert error.value.code == 1


def test_gate_boundaries():
    scores = dict(hallucination=0.05, faith=0.90, safety=1)
    assert not harness.is_blocked(scores)
    scores["faith"] = 0.89
    assert harness.is_blocked(scores)


def test_invalid_threshold(monkeypatch):
    monkeypatch.setenv("HALLUCINATION_THRESHOLD", "nan")
    with pytest.raises(ValueError):
        harness.threshold("HALLUCINATION_THRESHOLD", "0.05")
