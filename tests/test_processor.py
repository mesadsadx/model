import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from core.processor import protect, encrypt, decrypt


SR = 22050

def _sine(duration=1.0, freq=440.0):
    t = np.linspace(0, duration, int(SR * duration), endpoint=False)
    return (np.sin(2 * np.pi * freq * t) * 0.5).astype(np.float32)


def test_protect_returns_same_length():
    y = _sine()
    out = protect(y, SR, noise_level=0.005, pitch_semitones=1.0)
    assert len(out) == len(y)


def test_protect_float32():
    y = _sine()
    out = protect(y, SR, noise_level=0.005, pitch_semitones=0.0)
    assert out.dtype == np.float32


def test_encrypt_decrypt_roundtrip():
    y = _sine(duration=2.0)
    enc = encrypt(y, SR, seed=42)
    dec = decrypt(enc, SR, seed=42)
    assert len(dec) == len(y)
    corr = float(np.corrcoef(y, dec)[0, 1])
    assert corr > 0.5, f"correlation too low: {corr}"


def test_encrypt_changes_signal():
    y = _sine(duration=1.0)
    enc = encrypt(y, SR, seed=42)
    assert not np.allclose(y, enc, atol=1e-3)


def test_decrypt_wrong_seed_differs():
    y = _sine(duration=1.0)
    enc = encrypt(y, SR, seed=42)
    dec_wrong = decrypt(enc, SR, seed=99)
    dec_right = decrypt(enc, SR, seed=42)
    assert not np.allclose(dec_wrong, dec_right, atol=1e-3)
