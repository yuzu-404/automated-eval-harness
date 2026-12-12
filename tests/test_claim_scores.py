import pytest

from src.judge import Claim, Verdict, score_verdict


@pytest.mark.parametrize("flags, expected", [
    ([], 1.0),
    ([True], 1.0),
    ([True, False], 0.5),
    ([False], 0.0),
])
def test_claim_scoring(flags, expected):
    claims = [Claim(text=str(i), supported=flag) for i, flag in enumerate(flags)]
    verdict = Verdict(claims=claims, relevant_chunks=[False], reasoning="Test",
                      answer_relevance=0, safety_pass=False)
    result = score_verdict(verdict)
    assert result.faithfulness == expected
    assert result.hallucination_detected == (False in flags)
    assert result.unsupported_claims == [c.text for c in claims if not c.supported]
    assert not result.safety_pass
