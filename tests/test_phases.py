"""Tests for the frozen phase data and evaluation."""

import importlib.util
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import unified_murmur_pipeline as ump  # noqa: E402

_spec = importlib.util.spec_from_file_location("build_phases_db", os.path.join(ROOT, "data_build", "build_phases_db.py"))
bld = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bld)
DB = os.path.join(ROOT, "data", "phases_circor.db")


def _patients(n_per=None, seed=0):
    """Synthetic pool: two phases, four institutions, triage + echo labels incl. 'Not Set' and echo-only patients."""
    rng = np.random.default_rng(seed)
    sizes = n_per or {("phase_1", "WC2023"): 224, ("phase_1", "WVU"): 19, ("phase_2", "OBAFEMI_AWOLOWO_UNIVERSITY_AND_TEACHING_HOSPITALS"): 160,
                      ("phase_2", "KARDIOZENTRUM"): 43}
    rows = []
    for (ph, inst), n in sizes.items():
        for i in range(n):
            t = rng.choice([1.0, 0.0, np.nan], p=[0.35, 0.55, 0.10])
            e = rng.choice([1.0, 0.0, np.nan], p=[0.15, 0.05, 0.80])
            rows.append(dict(patientId=f"{ph}:{inst[:3]}{i}", phase=ph, institution=inst, label_triage=t, label_echo=e, label_echo_murmur=np.nan))
    return pd.DataFrame(rows).set_index("patientId")


def test_test_demo_rule():
    h = bld.has_test_word
    assert h("demo") and h("test test test UB || test test") and h("Este es un paciente de prueba aparentemente sano")
    assert h('["{\\"text\\": [\\"Test\\", \\"Some Author\\"], \\"deletedAt\\": null}"]')
    assert not h('["{\\"text\\": [\\"PO Criptorquidia y test\\u00edculo izquierdo\\"], \\"deletedAt\\": null}"]'), "testiculo is not a test patient"
    assert not h('["{\\"text\\": [\\"Test\\"], \\"deletedAt\\": \\"2025-01-01\\"}"]'), "a deleted entry does not count"
    assert not h('["{\\"text\\": [\\"Normal\\", \\"Dr Test\\"], \\"deletedAt\\": null}"]'), "author names (later elements) do not count"
    assert not h(None) and not h("Preterm") and not h(float("nan"))


def test_proportional_sample_is_exact_random_and_proportional():
    groups = {"a": [f"a{i}" for i in range(600)], "b": [f"b{i}" for i in range(300)], "c": [f"c{i}" for i in range(100)]}
    d1 = bld.proportional_sample(groups, 100, np.random.default_rng(1))
    assert sum(len(v) for v in d1.values()) == 100 and [len(d1[k]) for k in "abc"] == [60, 30, 10]
    d2 = bld.proportional_sample(groups, 100, np.random.default_rng(2))
    assert d1 != d2, "different seeds must give different samples"
    assert d1 == bld.proportional_sample(groups, 100, np.random.default_rng(1)), "same seed must reproduce"
    assert all(len(set(v)) == len(v) for v in d1.values())
    assert bld.proportional_sample(groups, 10_000, np.random.default_rng(1)) == groups
    odd = bld.proportional_sample({"x": list(range(7)), "y": list(range(5)), "z": list(range(3))}, 4, np.random.default_rng(3))
    assert sum(len(v) for v in odd.values()) == 4


def test_metric_sets_and_label_handling():
    P = _patients({("phase_1", "WC2023"): 60, ("phase_1", "WVU"): 12, ("phase_2", "KARDIOZENTRUM"): 40})
    rng = np.random.default_rng(0)
    score = {q: float(rng.random()) for q in P.index}
    # make the triage score perfect for phase 1 WC2023
    for q in P.index:
        if P.phase[q] == "phase_1" and P.institution[q] == "WC2023" and not np.isnan(P.label_triage[q]):
            score[q] = 0.9 if P.label_triage[q] == 1 else 0.1
    m = ump._ph_metric_sets(P, score)
    assert m["phase_1/triage/WC2023"]["auroc"] == 1.0
    n_lab = int(P[(P.phase == "phase_1")].label_triage.notna().sum())
    assert m["phase_1/triage/all"]["n_pos"] + m["phase_1/triage/all"]["n_neg"] == n_lab, "'Not Set' patients must leave the triage AUROC"
    echo_lab = int(P[(P.phase == "phase_1")].label_echo.notna().sum())
    assert m["phase_1/echo/all"]["n_pos"] + m["phase_1/echo/all"]["n_neg"] == echo_lab, "echo-only patients must stay in the echo AUROC"
    assert "phase_2/triage/WVU" not in m and "phase_2/triage/KARDIO" in m
    # restricting to a held-out set only scores those patients
    ids = set(list(P.index)[:30])
    m2 = ump._ph_metric_sets(P, score, ids)
    assert sum(v["n_pos"] + v["n_neg"] for k, v in m2.items() if k.endswith("/triage/all")) <= 30
    # one-class sets give NaN, not an error
    one = ump._ph_auc([1, 1, 1], [0.1, 0.2, 0.3])
    assert np.isnan(one["auroc"]) and one["n_pos"] == 3


def test_patient_score_is_mean_of_top_two():
    s = ump._ph_patient_scores(["a", "a", "a", "b", "b", "c"], [0.1, 0.9, 0.5, 0.2, 0.4, 0.7])
    assert abs(s["a"] - 0.7) < 1e-12 and abs(s["b"] - 0.3) < 1e-12 and abs(s["c"] - 0.7) < 1e-12


def test_digest_function_matches_between_builder_and_pipeline():
    f = pd.DataFrame(dict(uuid=["u1", "u2"], sha256=["s1", "s2"], patientId=["phase_1:a", "phase_1:b"], flag_dup_cross_patient=[False, True],
                          flag_all_zero=[False, False], flag_near_silent=[False, False], exclude_primary=[False, True], in_pool=[True, False]))
    p = pd.DataFrame(dict(phase=["phase_1", "phase_1"], institution=["WVU", "WC2023"], label_triage=[1.0, np.nan], label_echo=[np.nan, 0.0],
                          label_echo_murmur=[np.nan, np.nan], analysis=[True, False], in_pool=[True, False], n_files_primary=[5, 0]),
                     index=["phase_1:a", "phase_1:b"])
    d_b = bld.digests(f, p)
    f_db, p_db = f.copy(), p.copy()
    for c in ("flag_dup_cross_patient", "flag_all_zero", "flag_near_silent", "exclude_primary", "in_pool"):
        f_db[c] = f_db[c].astype(int)
    for c in ("analysis", "in_pool"):
        p_db[c] = p_db[c].astype(int)
    assert d_b == ump._ph_digests(f_db, p_db), "database round trip changes the digest"
    p_db.loc["phase_1:a", "label_triage"] = 0.0
    assert d_b != ump._ph_digests(f_db, p_db), "a label change must change the digest"


def test_challenge_phase_metrics_use_floor_for_missing_scores():
    P = _patients({("phase_1", "WC2023"): 30})
    rows = [dict(cohort="phase_1", patient_key=q, score=(None if i % 7 == 0 else float(i)), native=(None if i % 7 == 0 else float(i % 2)))
            for i, q in enumerate(P.index)]
    out = ump._challenge_phase_metrics(rows, P)
    assert set(out) == {"score", "native"} and "phase_1/triage/all" in out["score"]


def _need_db():
    if not os.path.exists(DB):
        print("   (skipped: data/phases_circor.db not present)")
        return False
    return True


def test_database_cleaning_and_pool_invariants():
    if not _need_db():
        return
    con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
    f = pd.read_sql("SELECT * FROM phase_files", con)
    p = pd.read_sql("SELECT * FROM phase_patients", con).set_index("patientId")
    stored = pd.read_sql("SELECT a.uuid, a.patient_id, a.project_name FROM audio_info a WHERE a.project_name LIKE 'phase_%'", con)
    con.close()
    pool = f[f.in_pool == 1]
    assert set(stored.uuid) == set(pool.uuid) and len(stored) == len(pool)
    P = p[(p.analysis == 1) & (p.in_pool == 1)]
    assert set(pool.patientId) == set(P.index)
    # nothing that should have been cleaned is in the pool
    assert (pool.flag_dup_cross_patient == 0).all() and (pool.flag_all_zero == 0).all() and (pool.flag_excluded_patient == 0).all()
    assert (P.flag_test_demo == 0).all() and (P.flag_other_site == 0).all() and (P.n_files_primary > 0).all()
    md5_owners = pool.groupby("md5").patientId.nunique()
    assert (md5_owners == 1).all(), "audio shared by different patients is still in the pool"
    sites = {"phase_1": {"WC2023", "WVU"}, "phase_2": {"OBAFEMI_AWOLOWO_UNIVERSITY_AND_TEACHING_HOSPITALS", "KARDIOZENTRUM"}}
    assert all(inst in sites[ph] for ph, inst in zip(P.phase, P.institution))
    assert set(stored.project_name) <= {"phase_1", "phase_2"} and (stored.patient_id.str.split(":").str[0] == stored.project_name).all()
    # Phase 2 pool: every triage-positive and every echo-labelled analysis patient is in it; Phase 1 is complete
    A = p[p.analysis == 1]
    a2 = A[A.phase == "phase_2"]
    assert (a2[(a2.label_triage == 1) | a2.label_echo.notna()].in_pool == 1).all()
    assert (A[A.phase == "phase_1"].in_pool == 1).all()
    # the negative sample is proportional to institution (within one patient)
    neg = a2[(a2.label_triage == 0) & a2.label_echo.isna()]
    drawn = neg[neg.in_pool == 1]
    tot = len(drawn)
    for inst, q in neg.groupby("institution"):
        assert abs(int((q.in_pool == 1).sum()) - tot * len(q) / len(neg)) <= 1.0, inst
    # no label is invented: labels come from the export's triage / echo fields only
    assert set(P.triage.dropna()) <= {"chd_suspected", "normal", "Not Set"} and set(P.echo_result.dropna()) <= {"Abnormal", "Normal"}
    assert P.label_triage.notna().sum() == P.triage.isin(["chd_suspected", "normal"]).sum()


def test_database_frozen_digests_and_circor_split():
    if not _need_db():
        return
    load = ump._ph_load(DB, verify=True)  # raises on a digest or SHA-256 mismatch
    assert len(load["rows"]) == int((load["f"].in_pool == 1).sum())
    assert ump._ph_digests(load["f"], load["p_all"]) == ump.PHASES_FROZEN
    # CirCor rows and split are identical to the database every training run used
    old = os.path.join(os.path.dirname(ROOT), "release_v2", "data", "ohh_physionet22.db")
    if os.path.exists(old):
        tr_new, va_new = ump.build_records(DB)
        tr_old, va_old = ump.build_records(old)
        assert [r[0] for r in tr_new] == [r[0] for r in tr_old] and [r[0] for r in va_new] == [r[0] for r in va_old]
        assert [r[2] for r in va_new] == [r[2] for r in va_old] and len({r[2] for r in va_new}) == 189


def test_challenge_phase_sets_labels_and_4k_conversion():
    smoke_db = os.path.join(ROOT, "data", "phases_circor_smoke.db")
    if not os.path.exists(smoke_db):
        print("   (skipped: data/phases_circor_smoke.db not present)")
        return
    _, val = ump.build_records(smoke_db)
    import unittest.mock as mock
    with mock.patch.object(ump, "PHASES_FROZEN", {"file_table": "", "patient_table": ""}):
        sets, P = ump._challenge_eval_sets_phases(smoke_db, val, smoke=False)
    assert set(sets) == {"physionet22_val", "phase_1", "phase_2"}
    for ph in ump.PHASES:
        assert {p for p, _l, _r in sets[ph]} == set(P.index[P.phase == ph]), "every pool patient must be in the Challenge set exactly once"
        for pid, label, recs in sets[ph]:
            want = P.label_triage[pid]
            assert label == (-1 if np.isnan(want) else int(want)) and len(recs) >= 1
            assert all(isinstance(b, (bytes, bytearray)) and site for b, site in recs)
        # 8 kHz and 16 kHz blobs both become 4 kHz int16 of the right length
        blob = sets[ph][0][2][0][0]
        x = ump._int16_at_4k(blob)
        assert x.dtype == np.int16 and 1000 < len(x) < 4000 * 40, (ph, len(x))
    # the metrics function used for the Challenge scores gives the same numbers as the AST's for the same continuous score
    rows = []
    rng = np.random.default_rng(3)
    for ph in ump.PHASES:
        for pid, _l, _r in sets[ph]:
            rows.append(dict(cohort=ph, patient_key=pid, score=float(rng.random()), native=float(rng.integers(0, 2))))
    out = ump._challenge_phase_metrics(rows, P)
    assert out["score"] == ump._ph_metric_sets(P, {r["patient_key"]: r["score"] for r in rows})


def test_cached_features_give_identical_logits():
    """Scoring from cached features must equal scoring from the audio, bit for bit (same batches, same model, same device)."""
    smoke_db = os.path.join(ROOT, "data", "phases_circor_smoke.db")
    experiment = "39_prod_hpss_focal"
    model_dir = ump._eval_resolve_weights([os.path.join(ROOT, "data", "weights")], experiment)
    if not os.path.isfile(smoke_db) or model_dir is None:
        print("   (skipped: smoke database or data/weights checkpoint not present)")
        return
    import torch
    snap = ump.EVAL_SNAPSHOT
    con = sqlite3.connect("file:" + smoke_db + "?mode=ro", uri=True)
    rows = con.execute("SELECT a.uuid, b.audio_file FROM audio_info a JOIN audio_raw_zstd b ON a.uuid = b.uuid WHERE a.project_name = 'phase_2' ORDER BY a.rowid LIMIT 21").fetchall()
    con.close()
    items = [dict(rel_path=u, label=0, is_train=False, audio_bytes=b) for u, b in rows]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    direct = ump._eval_score(experiment, model_dir, items, os.path.dirname(smoke_db), device, 4, False, snap, 0)
    feats = ump._eval_features(items, os.path.dirname(smoke_db), snap, 4, 0)
    cached = ump._eval_score(experiment, model_dir, items, os.path.dirname(smoke_db), device, 4, False, snap, 0, feats=feats)
    assert direct.shape == cached.shape == (21, 2)
    assert np.array_equal(direct, cached), float(np.abs(direct - cached).max())
    try:
        ump._eval_score(ump.EVAL_STOCK, None, items, os.path.dirname(smoke_db), device, 4, False, snap, 0, feats=feats)
        raise AssertionError("the stock model must refuse cached features")
    except ValueError:
        pass


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
