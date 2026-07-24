import math

from app.core.confidence import ConfidenceLevel, classify, classify_word, is_reviewable


def test_normal_confidence():
    assert classify(-0.1) == ConfidenceLevel.NORMAL
    assert classify(-0.34) == ConfidenceLevel.NORMAL  # right at the boundary


def test_low_confidence():
    assert classify(-0.5) == ConfidenceLevel.LOW


def test_very_low_confidence():
    assert classify(-0.9) == ConfidenceLevel.VERY_LOW


def test_is_reviewable_matches_classify():
    assert is_reviewable(-0.1) is False
    assert is_reviewable(-0.5) is True
    assert is_reviewable(-0.9) is True


def test_classify_word_high_probability_is_normal():
    assert classify_word(0.95) == ConfidenceLevel.NORMAL


def test_classify_word_low_probability_is_very_low():
    """The real bug this guards against: a linear probability like 0.10 is
    always >= NORMAL_THRESHOLD (-0.35) if compared directly, so naively
    reusing classify() on a raw word probability would never flag anything -
    caught by an actual failing assertion during development, not review."""
    assert classify_word(0.10) == ConfidenceLevel.VERY_LOW


def test_classify_word_agrees_with_classify_via_log_transform():
    probability = 0.5
    assert classify_word(probability) == classify(math.log(probability))


def test_classify_word_handles_zero_probability_without_crashing():
    assert classify_word(0.0) == ConfidenceLevel.VERY_LOW
