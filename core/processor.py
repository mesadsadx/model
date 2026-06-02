import numpy as np
import librosa
from pedalboard import Pedalboard, PitchShift, Distortion, Compressor


def protect(y: np.ndarray, sr: int, noise_level: float, pitch_semitones: float) -> np.ndarray:
    y_f32 = y.astype(np.float32)
    y_2d = y_f32.reshape(1, -1)
    board = Pedalboard([
        PitchShift(semitones=pitch_semitones),
        Distortion(drive_db=1.5),
        Compressor(threshold_db=-15),
    ])
    processed_2d = board(y_2d, sr)
    processed_y = processed_2d[0]
    noise = np.random.normal(0, noise_level, len(processed_y)).astype(np.float32)
    return processed_y + noise


def encrypt(y: np.ndarray, sr: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_fft = 2048
    hop_length = 512
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(D)
    phase = np.angle(D)
    n_bins, n_frames = magnitude.shape

    block_size = 16
    n_blocks = n_bins // block_size
    block_order = rng.permutation(n_blocks)

    scrambled_mag = magnitude.copy()
    for new_idx, old_idx in enumerate(block_order):
        scrambled_mag[new_idx * block_size:(new_idx + 1) * block_size, :] = \
            magnitude[old_idx * block_size:(old_idx + 1) * block_size, :]

    phase_noise = rng.uniform(-np.pi, np.pi, size=(n_bins, n_frames)).astype(np.float32)
    scrambled_phase = phase + phase_noise * 0.7

    D_encrypted = scrambled_mag * np.exp(1j * scrambled_phase)
    y_encrypted = librosa.istft(D_encrypted, hop_length=hop_length, length=len(y))

    scale = np.max(np.abs(y)) / (np.max(np.abs(y_encrypted)) + 1e-9)
    return (y_encrypted * scale).astype(np.float32)


def decrypt(y_enc: np.ndarray, sr: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_fft = 2048
    hop_length = 512

    D_enc = librosa.stft(y_enc, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(D_enc)
    phase = np.angle(D_enc)
    n_bins, n_frames = magnitude.shape

    block_size = 16
    n_blocks = n_bins // block_size
    block_order = rng.permutation(n_blocks)
    phase_noise = rng.uniform(-np.pi, np.pi, size=(n_bins, n_frames)).astype(np.float32)

    restored_phase = phase - phase_noise * 0.7

    inverse_order = np.argsort(block_order)
    restored_mag = magnitude.copy()
    for orig_idx, scrambled_idx in enumerate(inverse_order):
        restored_mag[orig_idx * block_size:(orig_idx + 1) * block_size, :] = \
            magnitude[scrambled_idx * block_size:(scrambled_idx + 1) * block_size, :]

    D_restored = restored_mag * np.exp(1j * restored_phase)
    y_restored = librosa.istft(D_restored, hop_length=hop_length, length=len(y_enc))

    peak = np.max(np.abs(y_restored))
    if peak > 0:
        y_restored = y_restored / peak * np.max(np.abs(y_enc))

    return y_restored.astype(np.float32)
