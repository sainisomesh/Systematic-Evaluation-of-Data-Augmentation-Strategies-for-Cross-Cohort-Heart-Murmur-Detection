"""Build a synthetic database with the study schema."""
import argparse
import hashlib
import io
import os
import sqlite3
import sys
import uuid
import wave

import numpy as np
import zstandard as zstd

NS = uuid.UUID("0b7d1c2e-5a3f-4d19-9c60-2f6e4a8b1d77")
SCHEMA = """
CREATE TABLE audio_info (
    patient_id TEXT, age REAL, height REAL, weight REAL, audio_file_name TEXT, recording_position TEXT,
    recording_location TEXT, recording_mode TEXT, is_male INTEGER, murmur_heard_this_location INTEGER,
    IS_POOR_QUALITY INTEGER, IS_INNOCENT_MURMUR INTEGER, has_murmur INTEGER, murmur_numeric REAL,
    echo_diagnosis_positive INTEGER, echo_and_murmur_positive INTEGER,
    murmur_heard_this_location_and_echo_positive INTEGER, project_name TEXT, uuid TEXT PRIMARY KEY,
    audio_file_path_in_s3 TEXT);
CREATE TABLE audio_raw_zstd (uuid TEXT PRIMARY KEY, audio_file BLOB);
"""
SITES = ["APEX", "LLSB", "MLSB", "ULSB", "URSB"]


def heart_sound(rng, sr, seconds, murmur):
    t = np.arange(int(sr * seconds)) / sr
    x = 0.02 * rng.normal(size=t.size)
    period = rng.uniform(0.7, 1.0)
    for k in np.arange(rng.uniform(0, period), seconds, period):
        for off, amp, f in ((0.0, 1.0, 55.0), (0.32 * period, 0.6, 80.0)):
            s = np.clip(t - k - off, 0, None)
            x += amp * np.exp(-s / 0.025) * np.sin(2 * np.pi * f * s) * (t >= k + off)
        if murmur:
            s = t - k - 0.06
            m = (s >= 0) & (s < 0.18)
            x += 0.25 * m * rng.normal(size=t.size)  # broadband burst after the first sound
    peak = max(1e-6, float(np.max(np.abs(x))))
    return (0.8 * x / peak).astype(np.float32)


def wav_bytes(x, sr):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "demo_phases.db"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; remove it first")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rng = np.random.default_rng(a.seed)
    cc = zstd.ZstdCompressor()
    db = sqlite3.connect(a.out)
    db.executescript(SCHEMA)
    # CirCor-like training/validation set: 40 participants, 10 with a murmur, 3 recordings each, 4 kHz
    for i in range(40):
        murmur = int(i < 10)
        for j in range(3):
            raw = wav_bytes(heart_sound(rng, 4000, 10, murmur), 4000)
            u = str(uuid.uuid5(NS, f"physionet22|{i}|{j}"))
            db.execute("INSERT INTO audio_info (patient_id, audio_file_name, recording_location, has_murmur, project_name, uuid) VALUES (?,?,?,?,?,?)",
                       (str(10000 + i), f"{10000 + i}_{SITES[j]}.wav", SITES[j], murmur, "physionet22", u))
            db.execute("INSERT INTO audio_raw_zstd VALUES (?,?)", (u, cc.compress(raw)))
    # two phases: (phase, institution, patients, sampling rate)
    plan = [("phase_1", "WC2023", 18, 8000), ("phase_1", "WVU", 6, 8000), ("phase_2", "OBAFEMI_AWOLOWO_UNIVERSITY_AND_TEACHING_HOSPITALS", 24, 16000), ("phase_2", "KARDIOZENTRUM", 16, 16000)]
    db.executescript("""
    CREATE TABLE phase_files (uuid TEXT, phase TEXT, patientId TEXT, patient_raw TEXT, institution TEXT, site TEXT, recordId TEXT, file TEXT, md5 TEXT, sha256 TEXT,
        sr INTEGER, dur REAL, rms REAL, peak REAL, clip_frac REAL, bytes INTEGER, flag_dup_cross_patient INTEGER, flag_all_zero INTEGER, flag_near_silent INTEGER,
        flag_excluded_patient INTEGER, exclude_primary INTEGER, info_clipped INTEGER, info_short INTEGER, info_long INTEGER, in_pool INTEGER);
    CREATE TABLE phase_patients (patientId TEXT, phase TEXT, patient_raw TEXT, institution TEXT, multi_institution INTEGER, triage TEXT, echo_result TEXT, echo_assoc TEXT,
        label_triage REAL, label_echo REAL, label_echo_murmur REAL, flag_test_demo INTEGER, flag_other_site INTEGER, info_placeholder_vitals INTEGER, n_files_all INTEGER,
        n_files_primary INTEGER, flag_no_audio INTEGER, analysis INTEGER, exclude_reason TEXT, in_pool INTEGER);
    CREATE TABLE dataset_info (key TEXT, value TEXT);""")
    n = 0
    for phase, inst, count, sr in plan:
        for i in range(count):
            n += 1
            raw_id = f"demo{n:03d}"
            pid = f"{phase}:{raw_id}"
            tri = rng.choice(["chd_suspected", "normal", "Not Set"], p=[0.4, 0.5, 0.1])
            echo = rng.choice(["Abnormal", "Normal", None], p=[0.2, 0.1, 0.7])
            lt = {"chd_suspected": 1.0, "normal": 0.0}.get(tri, np.nan)
            le = {"Abnormal": 1.0, "Normal": 0.0}.get(echo, np.nan)
            positive = int(lt == 1.0 or le == 1.0)
            for j, site in enumerate(SITES):
                raw = wav_bytes(heart_sound(rng, sr, 10, positive), sr)
                u = str(uuid.uuid5(NS, f"{phase}|{raw_id}|{site}"))
                md5, sha = hashlib.md5(raw).hexdigest(), hashlib.sha256(raw).hexdigest()
                db.execute("INSERT INTO audio_info (patient_id, audio_file_name, recording_location, project_name, uuid) VALUES (?,?,?,?,?)", (pid, f"{raw_id}_{site}.wav", site, phase, u))
                db.execute("INSERT INTO audio_raw_zstd VALUES (?,?)", (u, cc.compress(raw)))
                db.execute("INSERT INTO phase_files VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           (u, phase, pid, raw_id, inst, site, raw_id, f"{raw_id}_{site}.wav", md5, sha, sr, 10.0, 0.1, 0.8, 0.0, len(raw), 0, 0, 0, 0, 0, 0, 0, 0, 1))
            db.execute("INSERT INTO phase_patients VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (pid, phase, raw_id, inst, 0, tri, echo, None, lt, le, np.nan, 0, 0, 0, 5, 5, 0, 1, "", 1))
    db.executemany("INSERT INTO dataset_info VALUES (?,?)", [("kind", "synthetic demo; contains no patient data"), ("seed", str(a.seed))])
    db.commit()
    db.close()
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB): 40 CirCor-like participants, {n} phase patients, synthetic audio")


if __name__ == "__main__":
    main()
