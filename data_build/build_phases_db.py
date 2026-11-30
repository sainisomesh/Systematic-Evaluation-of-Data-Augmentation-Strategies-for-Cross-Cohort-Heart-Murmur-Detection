"""Clean the phase exports and merge the evaluation pool with CirCor."""
import argparse
import hashlib
import io
import json
import os
import re
import sqlite3
import sys
import time
import uuid
import wave

import numpy as np
import pandas as pd

SITES = {
    "phase_1": {"WC2023", "WVU"},
    "phase_2": {"OBAFEMI_AWOLOWO_UNIVERSITY_AND_TEACHING_HOSPITALS", "KARDIOZENTRUM"},
}
TEST_RE = re.compile(r"\b(test|demo|dummy|prueba)\b", re.I)
TEXT_COLS = ["notes", "echoFindings", "cathOutcomes", "consultationText", "clinicalAuscultationText"]
RMS_SILENT, CLIP_FRAC = 5e-4, 0.01
SEED_POOL = 20261121
NS = uuid.UUID("9b0f7a64-6f1e-4c63-8f0d-2f4a8c1d7e55")
NEEDED = ["recordId", "patientId", "institutionName", "heartSite", "fileName", "localPath", "sampleRate", "durationSec", "triageStatus",
          "echoResult", "echoMurmurAssociation", "patientWeight", "patientHeight", "patientGender", "source"] + TEXT_COLS


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def live_texts(cell):
    """Yield text from the export cells, including nested JSON values."""
    if not isinstance(cell, str) or not cell.strip():
        return []
    try:
        items = json.loads(cell)
    except ValueError:
        return [cell]
    if not isinstance(items, list):
        return [cell]
    out = []
    for item in items:
        try:
            d = json.loads(item) if isinstance(item, str) else item
        except ValueError:
            out.append(str(item))
            continue
        if isinstance(d, dict):
            if d.get("deletedAt") is None:
                text = d.get("text", [])
                out.append(text if isinstance(text, str) else " ".join(text[:1]))
        else:
            out.append(str(d))
    return out


def has_test_word(cell):
    return any(TEST_RE.search(t) for t in live_texts(cell))


def decode_wav(raw):
    w = wave.open(io.BytesIO(raw))
    if w.getsampwidth() != 2:
        raise ValueError("not 16-bit PCM")
    ch = w.getnchannels()
    if ch != 1:
        raise ValueError("the export is mono; a multi-channel file needs a channel rule first")
    x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    return w.getframerate(), x


def proportional_sample(groups, n, rng):
    """Draw n items from {group: sorted list} proportionally to group size (largest remainder), uniformly within a group."""
    total = sum(len(v) for v in groups.values())
    if n >= total:
        return {k: list(v) for k, v in groups.items()}
    keys = sorted(groups)
    quota = {k: n * len(groups[k]) / total for k in keys}
    take = {k: int(np.floor(quota[k])) for k in keys}
    left = n - sum(take.values())
    order = sorted(keys, key=lambda k: (-(quota[k] - take[k]), rng.random()))
    for k in order[:left]:
        take[k] += 1
    return {k: [groups[k][i] for i in sorted(rng.choice(len(groups[k]), size=take[k], replace=False))] for k in keys}


def build_tables(root, smoke=0, neg_n=1500, log=print):
    """-> (files, patients) frames with every flag and the pool; reads and hashes all audio once."""
    frames = []
    for phase in ("phase_1", "phase_2"):
        f = pd.read_csv(os.path.join(root, phase, f"{phase}_files.csv"), usecols=NEEDED, low_memory=False)
        f["phase"] = phase
        frames.append(f)
    f = pd.concat(frames, ignore_index=True)
    assert f.localPath.is_unique
    f["patient_raw"] = f.patientId
    f["patientId"] = f.phase + ":" + f.patient_raw  # one ID can occur in both phases; keep them separate patients
    log(f"{len(f)} files, {f.patientId.nunique()} patients in the export")

    # patient level
    g = f.groupby("patientId")
    p = pd.DataFrame(index=sorted(f.patientId.unique()))
    p["phase"] = g.phase.first().reindex(p.index)
    p["patient_raw"] = g.patient_raw.first().reindex(p.index)
    p["institution"] = g.institutionName.agg(lambda s: s.dropna().iloc[0] if s.notna().any() else "Unknown").reindex(p.index)
    p["multi_institution"] = (g.institutionName.nunique() > 1).reindex(p.index)
    p["triage"] = g.triageStatus.agg(lambda s: s.dropna().iloc[0] if s.notna().any() else None).reindex(p.index)
    p["echo_result"] = g.echoResult.agg(lambda s: s.dropna().iloc[0] if s.notna().any() else None).reindex(p.index)
    p["echo_assoc"] = g.echoMurmurAssociation.agg(lambda s: s.dropna().iloc[0] if s.notna().any() else None).reindex(p.index)
    for col, what in (("triageStatus", "triage"), ("echoResult", "echo")):
        bad = int((g[col].nunique(dropna=True) > 1).sum())
        if bad:
            raise SystemExit(f"{bad} patients have conflicting {what} values; a rule is needed first")
    p["label_triage"] = p.triage.map({"chd_suspected": 1.0, "normal": 0.0})
    p["label_echo"] = p.echo_result.map({"Abnormal": 1.0, "Normal": 0.0})
    p["label_echo_murmur"] = p.echo_assoc.map({"Yes": 1.0, "No": 0.0})
    testy = f[TEXT_COLS].apply(lambda col: col.map(has_test_word)).any(axis=1)
    test_pat = set(f.patientId[testy])
    p["flag_test_demo"] = p.index.isin(test_pat)
    p["flag_other_site"] = [inst not in SITES[ph] for inst, ph in zip(p.institution, p.phase)]
    pw, ph_ = g.patientWeight.max().reindex(p.index), g.patientHeight.max().reindex(p.index)
    p["info_placeholder_vitals"] = ((pw >= 200) | (ph_ >= 250)).fillna(False)

    # file level: decode and hash everything once
    rows = []
    t0 = time.time()
    for i, r in enumerate(f.itertuples()):
        raw = open(os.path.join(root, r.phase, r.localPath), "rb").read()
        sr, x = decode_wav(raw)
        rows.append((hashlib.md5(raw).hexdigest(), sha256_bytes(raw), sr, len(x) / sr, float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0,
                     float(np.mean(np.abs(x) >= 0.999)) if len(x) else 0.0, float(np.max(np.abs(x))) if len(x) else 0.0, len(raw)))
        if (i + 1) % 5000 == 0:
            log(f"  decoded {i + 1}/{len(f)} ({time.time() - t0:.0f} s)")
    a = pd.DataFrame(rows, columns=["md5", "sha256", "sr", "dur", "rms", "clip_frac", "peak", "bytes"], index=f.index)
    assert (a.sr.values == f.sampleRate.values).all() and (abs(a.dur.values - f.durationSec.values) < 0.05).all(), "audio header differs from the CSV"
    f = pd.concat([f, a], axis=1)
    f["uuid"] = [str(uuid.uuid5(NS, f"{r.phase}|{r.recordId}|{r.heartSite}|{r.fileName}")) for r in f.itertuples()]
    assert f.uuid.is_unique
    owners = f.groupby("md5").patientId.nunique()
    f["flag_dup_cross_patient"] = f.md5.map(owners).gt(1)
    f["flag_all_zero"] = f.peak == 0
    f["flag_near_silent"] = (f.rms < RMS_SILENT) & ~f.flag_all_zero
    f["info_clipped"] = f.clip_frac > CLIP_FRAC
    f["info_short"] = f.dur < 8
    f["info_long"] = f.dur > 12
    f["flag_excluded_patient"] = f.patientId.map(p.flag_test_demo | p.flag_other_site)
    f["exclude_primary"] = f.flag_dup_cross_patient | f.flag_all_zero | f.flag_excluded_patient
    p["n_files_all"] = f.groupby("patientId").size().reindex(p.index).astype(int)
    p["n_files_primary"] = f[~f.exclude_primary].groupby("patientId").size().reindex(p.index).fillna(0).astype(int)
    p["flag_no_audio"] = p.n_files_primary == 0
    p["analysis"] = ~p.flag_test_demo & ~p.flag_other_site & ~p.flag_no_audio
    p["exclude_reason"] = np.select([p.flag_test_demo, p.flag_other_site, p.flag_no_audio], ["test_or_demo", "other_site", "no_audio_left"], "")

    if smoke:  # tiny database for plumbing tests: `smoke` patients per institution x triage-label x echo-availability group
        keep = []
        for _, s in p[p.analysis].groupby(["institution", p.label_triage.fillna(-1), p.label_echo.notna()]):
            keep += list(s.index[:smoke])
        p["analysis"] = p.index.isin(keep)

    # pool
    rng = np.random.default_rng(SEED_POOL)
    p["in_pool"] = False
    a1 = p[(p.phase == "phase_1") & p.analysis]
    p.loc[a1.index, "in_pool"] = True
    a2 = p[(p.phase == "phase_2") & p.analysis]
    must = a2[(a2.label_triage == 1) | a2.label_echo.notna()]
    p.loc[must.index, "in_pool"] = True
    negs = a2[(a2.label_triage == 0) & a2.label_echo.isna()]
    neg_n = max(6, neg_n // 100) if smoke else neg_n
    groups = {inst: sorted(s.index) for inst, s in negs.groupby("institution")}
    drawn = proportional_sample(groups, neg_n, rng)
    p.loc[[q for v in drawn.values() for q in v], "in_pool"] = True
    f["in_pool"] = f.patientId.map(p.in_pool).fillna(False).astype(bool) & ~f.exclude_primary
    return f, p


def digests(f, p):
    fc = ["uuid", "sha256", "patientId", "flag_dup_cross_patient", "flag_all_zero", "flag_near_silent", "exclude_primary", "in_pool"]
    pc = ["phase", "institution", "label_triage", "label_echo", "label_echo_murmur", "analysis", "in_pool", "n_files_primary"]
    fm = lambda v: "" if pd.isna(v) else (str(int(v)) if isinstance(v, (bool, np.bool_, float, np.floating)) and float(v).is_integer() else str(v))
    fl = sorted("|".join(fm(v) for v in row) for row in f[fc].itertuples(index=False))
    pl = sorted(pid + "|" + "|".join(fm(v) for v in row) for pid, row in zip(p.index, p[pc].itertuples(index=False)))
    h = lambda lines: sha256_bytes("\n".join(lines).encode())
    return dict(file_table=h(fl), patient_table=h(pl))


def summary(f, p):
    out = {}
    for ph in ("phase_1", "phase_2"):
        q = p[p.phase == ph]
        s = {"patients_export": int(len(q)), "files_export": int((f.phase == ph).sum()),
             "excluded_test_or_demo": int(q.flag_test_demo.sum()), "excluded_other_site": int((q.flag_other_site & ~q.flag_test_demo).sum()),
             "excluded_no_audio_left": int((q.flag_no_audio & ~q.flag_test_demo & ~q.flag_other_site).sum()),
             "analysis_patients": int(q.analysis.sum()), "pool_patients": int(q.in_pool.sum()),
             "files_dup_cross_patient": int(f[(f.phase == ph) & f.flag_dup_cross_patient & ~f.flag_excluded_patient].shape[0]),
             "files_all_zero": int((f[f.phase == ph].flag_all_zero & ~f[f.phase == ph].flag_excluded_patient).sum()),
             "pool_files": int(f[(f.phase == ph) & f.in_pool].shape[0])}
        for inst, qi in q[q.analysis].groupby("institution"):
            pool = qi[qi.in_pool]
            s[f"{inst}"] = dict(analysis=int(len(qi)), pool=int(len(pool)),
                                triage_pos=int((pool.label_triage == 1).sum()), triage_neg=int((pool.label_triage == 0).sum()),
                                triage_not_set=int(pool.label_triage.isna().sum()),
                                echo_abn=int((pool.label_echo == 1).sum()), echo_norm=int((pool.label_echo == 0).sum()),
                                triage_pos_population=int((qi.label_triage == 1).sum()), triage_neg_population=int((qi.label_triage == 0).sum()))
        out[ph] = s
    return out


def stage_phases(a):
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; remove it first (nothing is overwritten)")
    import zstandard as zstd
    f, p = build_tables(a.root, a.smoke, a.neg_sample)
    dg = digests(f, p)
    sm = summary(f, p)
    print(json.dumps(sm, indent=1))
    cctx = zstd.ZstdCompressor()
    out = sqlite3.connect(a.out)
    out.executescript("""
    CREATE TABLE audio_info (
        patient_id TEXT, age REAL, height REAL, weight REAL, audio_file_name TEXT, recording_position TEXT,
        recording_location TEXT, recording_mode TEXT, is_male INTEGER, murmur_heard_this_location INTEGER,
        IS_POOR_QUALITY INTEGER, IS_INNOCENT_MURMUR INTEGER, has_murmur INTEGER, murmur_numeric REAL,
        echo_diagnosis_positive INTEGER, echo_and_murmur_positive INTEGER,
        murmur_heard_this_location_and_echo_positive INTEGER, project_name TEXT, uuid TEXT PRIMARY KEY,
        audio_file_path_in_s3 TEXT);
    CREATE TABLE audio_raw_zstd (uuid TEXT PRIMARY KEY, audio_file BLOB);""")
    keep = f[f.in_pool].sort_values(["phase", "patientId", "recordId", "heartSite"], kind="stable")
    t0 = time.time()
    for i, r in enumerate(keep.itertuples()):
        raw = open(os.path.join(a.root, r.phase, r.localPath), "rb").read()
        if sha256_bytes(raw) != r.sha256:
            raise SystemExit("a file changed while the database was being written")
        out.execute("INSERT INTO audio_info (patient_id, audio_file_name, recording_location, project_name, uuid) VALUES (?,?,?,?,?)",
                    (r.patientId, r.fileName, r.heartSite, r.phase, r.uuid))
        out.execute("INSERT INTO audio_raw_zstd VALUES (?,?)", (r.uuid, cctx.compress(raw)))
        if (i + 1) % 500 == 0:
            out.commit()
            print(f"  stored {i + 1}/{len(keep)} ({time.time() - t0:.0f} s)", flush=True)
    keep_cols_f = ["uuid", "phase", "patientId", "patient_raw", "institutionName", "heartSite", "recordId", "fileName", "md5", "sha256", "sr", "dur", "rms",
                   "peak", "clip_frac", "bytes", "flag_dup_cross_patient", "flag_all_zero", "flag_near_silent", "flag_excluded_patient",
                   "exclude_primary", "info_clipped", "info_short", "info_long", "in_pool"]
    ft = f[keep_cols_f].rename(columns={"institutionName": "institution", "heartSite": "site", "fileName": "file"}).copy()
    for c in [c for c in ft.columns if c.startswith(("flag_", "exclude_", "info_", "in_pool"))]:
        ft[c] = ft[c].astype(int)
    ft.to_sql("phase_files", out, index=False)
    pt = p.reset_index(names="patientId").copy()
    for c in [c for c in pt.columns if c.startswith(("flag_", "info_")) or c in ("analysis", "in_pool", "multi_institution")]:
        pt[c] = pt[c].astype(int)
    pt.to_sql("phase_patients", out, index=False)
    info = {"created": time.strftime("%Y-%m-%d"), "cohorts": "phase_1, phase_2", "neg_sample": a.neg_sample, "pool_seed": SEED_POOL,
            "smoke": a.smoke, "digest_file_table": dg["file_table"], "digest_patient_table": dg["patient_table"],
            "summary": json.dumps(sm)}
    out.execute("CREATE TABLE dataset_info (key TEXT, value TEXT)")
    out.executemany("INSERT INTO dataset_info VALUES (?,?)", [(k, str(v)) for k, v in info.items()])
    out.commit()
    out.close()
    json.dump(dict(digests=dg, summary=sm, neg_sample=a.neg_sample, pool_seed=SEED_POOL, smoke=a.smoke),
              open(os.path.splitext(a.out)[0] + "_manifest.json", "w"), indent=1)
    print("wrote", a.out, os.path.getsize(a.out) / 1e9, "GB")


def stage_merge(a):
    import zstandard  # noqa: F401  (stage 2 only copies blobs; checked so that a broken environment fails early)
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; remove it first")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out = sqlite3.connect(a.out)
    out.executescript("""
    CREATE TABLE audio_info (
        patient_id TEXT, age REAL, height REAL, weight REAL, audio_file_name TEXT, recording_position TEXT,
        recording_location TEXT, recording_mode TEXT, is_male INTEGER, murmur_heard_this_location INTEGER,
        IS_POOR_QUALITY INTEGER, IS_INNOCENT_MURMUR INTEGER, has_murmur INTEGER, murmur_numeric REAL,
        echo_diagnosis_positive INTEGER, echo_and_murmur_positive INTEGER,
        murmur_heard_this_location_and_echo_positive INTEGER, project_name TEXT, uuid TEXT PRIMARY KEY,
        audio_file_path_in_s3 TEXT);
    CREATE TABLE audio_raw_zstd (uuid TEXT PRIMARY KEY, audio_file BLOB);""")
    src = sqlite3.connect("file:" + a.src_db + "?mode=ro", uri=True)
    cols = [r[1] for r in src.execute("pragma table_info(audio_info)")]
    ph = ",".join("?" * len(cols))
    rows = src.execute(f"SELECT {','.join('a.' + c for c in cols)} FROM audio_info a WHERE a.project_name = 'physionet22' COLLATE NOCASE ORDER BY a.rowid").fetchall()
    out.executemany(f"INSERT INTO audio_info ({','.join(cols)}) VALUES ({ph})", rows)
    n_circor = len(rows)
    blobs = dict(src.execute("SELECT r.uuid, r.audio_file FROM audio_raw_zstd r JOIN audio_info a ON a.uuid = r.uuid WHERE a.project_name = 'physionet22' COLLATE NOCASE"))
    out.executemany("INSERT INTO audio_raw_zstd VALUES (?,?)", [(r[cols.index("uuid")], blobs[r[cols.index("uuid")]]) for r in rows])
    del blobs
    out.commit()
    out.execute("ATTACH DATABASE ? AS ph", (a.phases_db,))
    out.execute("INSERT INTO audio_info SELECT * FROM ph.audio_info ORDER BY rowid")
    out.execute("INSERT INTO audio_raw_zstd SELECT * FROM ph.audio_raw_zstd ORDER BY rowid")
    for t in ("phase_files", "phase_patients"):
        out.execute(f"CREATE TABLE {t} AS SELECT * FROM ph.{t}")
    out.execute("CREATE TABLE dataset_info AS SELECT * FROM ph.dataset_info")
    out.execute("INSERT INTO dataset_info VALUES ('physionet22_rows', ?)", (str(n_circor),))
    out.execute("INSERT INTO dataset_info VALUES ('physionet22_source_db_bytes', ?)", (str(os.path.getsize(a.src_db)),))
    out.commit()
    out.execute("DETACH DATABASE ph")
    out.close()
    print("wrote", a.out, os.path.getsize(a.out) / 1e9, "GB;", n_circor, "PhysioNet22 recordings in source row order")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    s1 = sub.add_parser("phases")
    s1.add_argument("--root", required=True)
    s1.add_argument("--out", required=True)
    s1.add_argument("--neg-sample", type=int, default=1500, dest="neg_sample")
    s1.add_argument("--smoke", type=int, default=0, help="keep only this many patients per institution/label/echo group (plumbing tests)")
    s2 = sub.add_parser("merge")
    s2.add_argument("--phases-db", required=True, dest="phases_db")
    s2.add_argument("--src-db", required=True, dest="src_db")
    s2.add_argument("--out", required=True)
    a = ap.parse_args()
    {"phases": stage_phases, "merge": stage_merge}[a.stage](a)
