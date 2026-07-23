from app.core.hallucination import detect_repetition_loop


def test_detects_reported_examples():
    """The exact patterns reported as real hallucination loops."""
    assert detect_repetition_loop("یہ گلگے گلگے گلگے بات ہے") == "گلگے"
    assert detect_repetition_loop("اللہ کی رحمہ رحمہ رحمہ رحمہ ہے") == "رحمہ"
    assert detect_repetition_loop("یہ بھی بھی بھی ٹھیک ہے") == "بھی"
    assert detect_repetition_loop("اعلی ابراہیم اعلی ابراہیم اعلی ابراہیم") == "اعلی ابراہیم"


def test_does_not_flag_genuine_two_word_dhikr():
    assert detect_repetition_loop("اللہ اللہ") is None


def test_does_not_flag_normal_sentence():
    assert detect_repetition_loop("یہ بات بالکل ٹھیک اور واضح ہے کوئی مسئلہ نہیں") is None


def test_empty_text():
    assert detect_repetition_loop("") is None


def test_three_word_phrase_repetition():
    assert detect_repetition_loop("ایک دو تین ایک دو تین ایک دو تین") == "ایک دو تین"
