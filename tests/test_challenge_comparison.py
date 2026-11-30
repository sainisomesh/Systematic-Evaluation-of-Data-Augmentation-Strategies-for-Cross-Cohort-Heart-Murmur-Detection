"""Tests for Challenge scoring and source compatibility."""

import argparse
import ast
import io
import os
import sys
import tempfile
import warnings

import numpy as np
import soundfile as sf
import torch
import zstandard as zstd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import unified_murmur_pipeline as ump

warnings.filterwarnings("ignore", message="A single label was found", category=UserWarning)


def _logits_for_probs(probs):
    """Build (N, 2) logits whose softmax[:, 1] equals the requested probabilities."""
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.stack([np.zeros_like(probs), np.log(probs / (1 - probs))], axis=1)


def _wav_zstd(x, sr):
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    return zstd.ZstdCompressor().compress(buf.getvalue())


def test_patient_auc_matches_pipeline_bootstrap():
    """The entries' patient AUROC and 95% CI equal compute_patient_metrics without temperature scaling."""
    rng = np.random.default_rng(0)
    labels = (rng.random(60) < 0.3).astype(int)
    logits = _logits_for_probs(np.clip(rng.random(60) * 0.6 + labels * 0.3, 0.01, 0.99))
    val_records = [(f"r{i}", int(labels[i]), f"p{i}") for i in range(60)]
    m = ump.compute_patient_metrics(logits=logits, labels=None, rel_paths=[r[0] for r in val_records],
                                    val_records=val_records, apply_temperature_scaling=False, bootstrap_samples=200)
    probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1)[:, 1].numpy()
    auc, ci = ump._patient_auc_with_ci(labels.tolist(), [float(p) for p in probs], bootstrap_samples=200)
    assert auc == m["auc_roc"] and ci == [m["auc_roc_ci_low"], m["auc_roc_ci_high"]], (auc, ci, m["auc_roc"])
    assert m["temperature"] == 1.0
    print("PASS: patient AUROC and bootstrap CI match compute_patient_metrics at T = 1")


def test_int16_at_4k():
    """4 kHz int16 audio is unchanged; 16 kHz audio is resampled to a quarter of the samples."""
    x4 = (8000 * np.sin(2 * np.pi * 50 * np.arange(8000) / 4000)).astype(np.int16)
    assert np.array_equal(ump._int16_at_4k(_wav_zstd(x4, 4000)), x4)
    x16 = (8000 * np.sin(2 * np.pi * 50 * np.arange(32000) / 16000)).astype(np.int16)
    y16 = ump._int16_at_4k(_wav_zstd(x16, 16000))
    assert y16.dtype == np.int16 and len(y16) == 8000
    assert np.max(np.abs(y16[400:-400].astype(int) - x4[400:-400].astype(int))) < 200
    print("PASS: _int16_at_4k keeps 4 kHz audio and resamples 16 kHz audio")


def test_strip_edge_zeros():
    """Only leading and trailing runs of exact zeros are removed."""
    x = np.array([0, 0, 3, 0, -2, 0], dtype=np.int16)
    assert ump._strip_edge_zeros(x).tolist() == [3, 0, -2]
    assert len(ump._strip_edge_zeros(np.zeros(5, dtype=np.int16))) == 0
    print("PASS: edge-zero stripping")


def test_patches_apply_to_archives():
    """Every compatibility edit matches the archived entry code exactly (needs the downloaded archives)."""
    roots = ump._challenge_search_roots(argparse.Namespace(challenge_dir=os.path.join(ROOT, "data", "challenge")))
    for entry, spec in ump.CHALLENGE_ENTRIES.items():
        if ump._find_path(roots, lambda p: os.path.basename(p) in (spec["zip"], spec["zip"] + ".bin")) is None:
            print(f"SKIPPED: {spec['zip']} not in data/challenge ")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            _code, applied, digest = ump._challenge_source(entry, roots, tmp, smoke=True)
        assert digest == spec["sha256"]
        assert len(applied) == len(ump.CHALLENGE_PATCHES[entry]) + len(ump.CHALLENGE_SMOKE_PATCHES[entry])
    print("PASS: compatibility edits apply to the archived entry code")


if __name__ == "__main__":
    test_patient_auc_matches_pipeline_bootstrap()
    test_int16_at_4k()
    test_strip_edge_zeros()
    test_patches_apply_to_archives()
    print("Challenge tests passed.")
