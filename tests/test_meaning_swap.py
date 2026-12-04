import pytest

from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import canonical_json, digest
from decisionlift.evaluations.A import meaning_swap as ms
from decisionlift.features.questions.provider import semantic_question
from decisionlift.features.questions.templates import REGRESSION_LABELS


def _binary():
    text = ('For the dataset row described by the supplied text, does the evidence support '
            '"toxic comment" rather than "non-toxic comment" as the value of "comment toxicity"? '
            'All supplied text fields belong to that one row.')
    return {"state": {"text": {"comment": "hello"}, "task": {"classes": ["non-toxic comment", "toxic comment"]}},
            "question": {"kind": "binary_probability", "text": text, "positive_class": "toxic comment",
                         "other_class": "non-toxic comment"}}


def _regression():
    return {"state": {"text": {"title": "a book"}},
            "question": {"kind": "ordered_choice", "text": "lower or higher?",
                         "allowed_answers": [{"score": v, "meaning": REGRESSION_LABELS[v]} for v in range(-4, 5)]}}


def test_binary_swap_reverses_question_polarity_only():
    original = _binary()
    swapped = ms.swap(original)
    q = swapped["question"]
    assert q["positive_class"] == "non-toxic comment" and q["other_class"] == "toxic comment"
    assert 'support "non-toxic comment" rather than "toxic comment"' in q["text"]
    assert swapped["state"] == original["state"]
    assert original["question"]["positive_class"] == "toxic comment"  # input untouched
    assert ms.swap(swapped) == original  # an involution


def test_regression_swap_mirrors_meanings_and_keeps_scores():
    swapped = ms.swap(_regression())
    levels = swapped["question"]["allowed_answers"]
    assert [x["score"] for x in levels] == list(range(-4, 5))
    assert [x["meaning"] for x in levels] == [REGRESSION_LABELS[-v] for v in range(-4, 5)]
    criteria = semantic_question(swapped["question"])["criteria"]
    assert criteria[0] == REGRESSION_LABELS[4]  # the change reaches the model-facing semantics


def test_multiclass_and_ambiguous_binary_are_rejected():
    with pytest.raises(ValueError):
        ms.swap({"state": {}, "question": {"kind": "choice", "text": "x", "allowed_answers": ["a", "b"]}})
    bad = _binary()
    bad["question"]["text"] += ' Not "toxic comment".'
    with pytest.raises(ValueError):
        ms.swap(bad)


def test_effect_distinguishes_following_from_ignoring():
    reference = [0.2, 0.8]
    follows = ms.effect(reference, [0.8, 0.2], "binary_probability")
    ignores = ms.effect(reference, [0.2, 0.8], "binary_probability")
    assert follows["tv_realigned"] == pytest.approx(0) and follows["tv_unrealigned"] == pytest.approx(0.6)
    assert ignores["tv_realigned"] == pytest.approx(0.6) and ignores["tv_unrealigned"] == pytest.approx(0)
    assert ms.summarize([follows])["meaning_following"] == pytest.approx(1)
    assert ms.summarize([ignores])["meaning_following"] is None  # no unrealigned movement at all
    assert ms.summarize([follows, ignores])["meaning_following"] == pytest.approx(0)
    level = ms.effect([0] * 6 + [1, 0, 0], [0, 0, 1] + [0] * 6, "ordered_choice")
    assert level["tv_realigned"] == pytest.approx(0)
    assert level["expected_level_realigned"] == pytest.approx(2)


def test_section_leaves_the_registered_a2_identity_unchanged():
    top = load_yaml("A2")
    assert "sections" not in top and "meaning_swap" not in top["studies"]
    section = load_yaml("A2/meaning_swap")
    assert set(section["qualifying_datasets"]) <= set(top["qualifying_datasets"])
    assert section["requests_per_dataset"] == top["requests_per_dataset"]
    assert digest(top) == digest(load_yaml("A2"))
    assert canonical_json(section)
