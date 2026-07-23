from app.core.confidence import ConfidenceLevel, classify, is_reviewable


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
