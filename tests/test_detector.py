import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from core.detector import DetectionResult, detect_heuristic


SR = 22050

def _sine(duration=1.0, freq=440.0):
    t = np.linspace(0, duration, int(SR * duration), endpoint=False)
    return (np.sin(2 * np.pi * freq * t) * 0.5).astype(np.float32)

def _noise(duration=1.0):
    rng = np.random.default_rng(0)
    return rng.normal(0, 0.1, int(SR * duration)).astype(np.float32)


def test_heuristic_returns_detection_result():
    y = _sine()
    result = detect_heuristic(y, SR)
    assert isinstance(result, DetectionResult)


def test_heuristic_scores_in_range():
    y = _sine()
    result = detect_heuristic(y, SR)
    assert 0.0 <= result.fake_score <= 100.0
    assert 0.0 <= result.real_score <= 100.0
    assert 0.0 <= result.confidence <= 100.0


def test_heuristic_scores_sum_to_100():
    y = _noise()
    result = detect_heuristic(y, SR)
    total = result.fake_score + result.real_score
    assert abs(total - 100.0) < 1.0, f"Expected sum ~100, got {total}"


def test_heuristic_has_details():
    y = _sine()
    result = detect_heuristic(y, SR)
    assert result.details is not None
    assert len(result.details) == 6


def test_heuristic_sine_is_ai_like():
    y = _sine(duration=3.0)
    result = detect_heuristic(y, SR)
    assert result.fake_score > 40.0, f"Sine should look AI-like, got {result.fake_score}"


def test_heuristic_model_name():
    y = _sine()
    result = detect_heuristic(y, SR)
    assert result.model == "heuristic"
