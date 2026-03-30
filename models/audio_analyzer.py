import librosa
import numpy as np

def extract_features(audio_path, sr=22050):
    """Extract prosody and speech features from an audio file."""
    try:
        y, sr = librosa.load(audio_path, sr=sr, duration=30)
    except Exception as e:
        raise ValueError(f"Could not load audio file: {e}")

    features = {}

    # ── MFCCs (vocal tract shape) ──────────────────────────────────────────
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    features['mfcc_mean'] = np.mean(mfcc, axis=1)
    features['mfcc_std']  = np.std(mfcc, axis=1)

    # ── Pitch / F0 (monotone = low std = ASD marker) ──────────────────────
    try:
        f0, voiced, _ = librosa.pyin(y, fmin=75, fmax=300)
        f0_voiced = f0[voiced == 1] if voiced is not None else np.array([])
    except Exception:
        f0_voiced = np.array([])

    features['pitch_mean']  = float(np.nanmean(f0_voiced)) if len(f0_voiced) > 0 else 0.0
    features['pitch_std']   = float(np.nanstd(f0_voiced))  if len(f0_voiced) > 0 else 0.0
    features['pitch_range'] = float(np.nanmax(f0_voiced) - np.nanmin(f0_voiced)) if len(f0_voiced) > 1 else 0.0

    # ── Zero Crossing Rate (speech rate proxy) ────────────────────────────
    zcr = librosa.feature.zero_crossing_rate(y)
    features['zcr_mean'] = float(np.mean(zcr))

    # ── RMS Energy (vocal effort & variation) ─────────────────────────────
    rms = librosa.feature.rms(y=y)
    features['rms_mean'] = float(np.mean(rms))
    features['rms_std']  = float(np.std(rms))

    # ── Spectral Centroid (voice brightness / clarity) ────────────────────
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features['spectral_centroid_mean'] = float(np.mean(spec_centroid))

    # ── Pause Detection (unusual silence patterns) ────────────────────────
    intervals  = librosa.effects.split(y, top_db=30)
    total_dur  = len(y) / sr
    speech_dur = sum((e - s) for s, e in intervals) / sr
    features['pause_ratio'] = float(1 - (speech_dur / total_dur)) if total_dur > 0 else 0.0
    features['pause_count'] = max(0, len(intervals) - 1)

    # ── Flatten to 1D vector (for future ML use) ──────────────────────────
    vec = np.concatenate([
        features['mfcc_mean'],
        features['mfcc_std'],
        [
            features['pitch_mean'],
            features['pitch_std'],
            features['pitch_range'],
            features['zcr_mean'],
            features['rms_mean'],
            features['rms_std'],
            features['spectral_centroid_mean'],
            features['pause_ratio'],
            features['pause_count']
        ]
    ])

    return vec, features


def rule_based_score(features: dict) -> float:
    """
    Returns 0.0 (typical) to 1.0 (high ASD speech markers).
    Based on published prosody and flat-affect literature.
    Each feature contributes a weighted sub-score.
    """
    score   = 0.0
    total_w = 0.0

    # ── 1. Pitch variability (weight 0.30) ────────────────────────────────
    # Low std = monotone = strong ASD marker
    w = 0.30
    if   features['pitch_std'] < 10:   score += w * 1.0
    elif features['pitch_std'] < 20:   score += w * 0.75
    elif features['pitch_std'] < 30:   score += w * 0.40
    elif features['pitch_std'] < 50:   score += w * 0.15
    else:                              score += w * 0.0
    total_w += w

    # ── 2. Pause ratio (weight 0.25) ──────────────────────────────────────
    # High silence ratio = irregular rhythm
    w = 0.25
    if   features['pause_ratio'] > 0.55:  score += w * 1.0
    elif features['pause_ratio'] > 0.45:  score += w * 0.70
    elif features['pause_ratio'] > 0.35:  score += w * 0.35
    else:                                 score += w * 0.0
    total_w += w

    # ── 3. RMS energy variation (weight 0.25) ─────────────────────────────
    # Low variation = flat vocal energy = reduced affect
    w = 0.25
    if   features['rms_std'] < 0.015:  score += w * 1.0
    elif features['rms_std'] < 0.030:  score += w * 0.65
    elif features['rms_std'] < 0.050:  score += w * 0.25
    else:                              score += w * 0.0
    total_w += w

    # ── 4. Spectral centroid (weight 0.20) ────────────────────────────────
    # Low centroid = muffled / flat speech quality
    w = 0.20
    if   features['spectral_centroid_mean'] < 1200:  score += w * 1.0
    elif features['spectral_centroid_mean'] < 1600:  score += w * 0.60
    elif features['spectral_centroid_mean'] < 2000:  score += w * 0.20
    else:                                            score += w * 0.0
    total_w += w

    return round(score / total_w, 4) if total_w > 0 else 0.0


def interpret_features(features: dict) -> dict:
    """
    Returns human-readable interpretation of each feature
    for display in the Streamlit UI.
    """
    return {
        'pitch_variability': {
            'value': f"{features['pitch_std']:.1f} Hz",
            'status': 'Low (monotone)' if features['pitch_std'] < 30
                      else 'Normal' if features['pitch_std'] < 60
                      else 'High (expressive)',
            'flag': features['pitch_std'] < 30
        },
        'pause_ratio': {
            'value': f"{features['pause_ratio']*100:.1f}%",
            'status': 'High (irregular pauses)' if features['pause_ratio'] > 0.45
                      else 'Normal',
            'flag': features['pause_ratio'] > 0.45
        },
        'vocal_energy_variation': {
            'value': f"{features['rms_std']:.4f}",
            'status': 'Low (flat affect)' if features['rms_std'] < 0.03
                      else 'Normal',
            'flag': features['rms_std'] < 0.03
        },
        'speech_clarity': {
            'value': f"{features['spectral_centroid_mean']:.0f} Hz",
            'status': 'Low (muffled)' if features['spectral_centroid_mean'] < 1600
                      else 'Normal',
            'flag': features['spectral_centroid_mean'] < 1600
        }
    }