"""Tests for offline patient metrics and their inputs."""
import importlib.util
import os
import sqlite3
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import unified_murmur_pipeline as ump  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase_metrics", os.path.join(ROOT, "analysis", "phase_metrics.py"))
pm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pm)
DB = os.path.join(ROOT, "data", "phases_circor.db")


def test_rank_auc_equals_sklearn_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(50):
        y = rng.integers(0, 2, 200)
        s = np.round(rng.random(200), 1)  # many ties
        if 0 < y.sum() < len(y):
            assert abs(pm.auc(y, s) - roc_auc_score(y, s)) < 1e-12
    assert np.isnan(pm.auc([1, 1, 1], [0.1, 0.2, 0.3]))


def test_bootstrap_interval_brackets_estimate_and_is_deterministic():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = y * 0.5 + rng.random(300)
    b = pm.boot_auc(y, s, n=300)
    assert b["lo"] < b["auroc"] < b["hi"] and b == pm.boot_auc(y, s, n=300)
    s2 = rng.random(300)
    bd = pm.boot_auc(y, s, n=300, s2=s2)
    assert bd["diff_lo"] < bd["diff"] < bd["diff_hi"] and abs(bd["diff"] - (pm.auc(y, s) - pm.auc(y, s2))) < 1e-12


def test_offline_equals_kernel_on_database():
    if not os.path.exists(DB):
        print("   (skipped: data/phases_circor.db not present)")
        return
    con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
    rows = con.execute("SELECT a.uuid, a.patient_id, a.project_name FROM audio_info a WHERE a.project_name IN ('phase_1','phase_2') ORDER BY a.rowid").fetchall()
    con.close()
    files, P = pm.load_frozen(DB)
    rng = np.random.default_rng(7)
    lab = P.label_triage.fillna(P.label_echo).fillna(0)
    logits, uuids = {}, {}
    for ph in pm.PHASES:
        r = [x for x in rows if x[2] == ph]
        uuids[ph] = [x[0] for x in r]
        z = rng.normal(size=(len(r), 2)).astype(np.float32)
        z[:, 1] += np.array([1.2 * lab[x[1]] for x in r], dtype=np.float32)  # a model with signal
        logits[ph] = z
    # kernel path (pipeline functions)
    import torch
    kscore = {}
    for ph in pm.PHASES:
        prob = torch.softmax(torch.tensor(logits[ph]), dim=-1)[:, 1].numpy()
        kscore.update(ump._ph_patient_scores([x[1] for x in rows if x[2] == ph], prob))
    kmet = ump._ph_metric_sets(P, kscore)
    # offline path
    oscore = {}
    for ph in pm.PHASES:
        oscore.update(pm.patient_scores(logits[ph], uuids[ph], files))
    assert set(oscore) == set(kscore) == set(P.index)
    assert max(abs(oscore[q] - kscore[q]) for q in oscore) < 1e-6, "patient scores differ between kernel and offline paths"
    oset = pm.sets_for(P, oscore)
    assert set(oset) == {k for k in kmet if not (kmet[k]["n_pos"] + kmet[k]["n_neg"] == 0)}
    for k, (y, s) in oset.items():
        assert abs(pm.auc(y, s) - kmet[k]["auroc"]) < 1e-6, k
        assert int(y.sum()) == kmet[k]["n_pos"] and int(len(y) - y.sum()) == kmet[k]["n_neg"], k
    # dropping near-silent recordings can only remove recordings, never patients that have other recordings
    strict = pm.patient_scores(logits["phase_2"], uuids["phase_2"], files, drop_silent=True)
    assert set(strict) <= set(oscore)


def test_cmd_eval_end_to_end_on_fabricated_outputs():
    if not os.path.exists(DB):
        print("   (skipped: data/phases_circor.db not present)")
        return
    import argparse, json, tempfile
    con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
    rows = con.execute("SELECT a.uuid, a.patient_id, a.project_name FROM audio_info a WHERE a.project_name IN ('phase_1','phase_2') ORDER BY a.rowid").fetchall()
    con.close()
    files, P = pm.load_frozen(DB)
    lab = P.label_triage.fillna(P.label_echo).fillna(0)
    tmp = tempfile.mkdtemp()
    out = os.path.join(tmp, "phases_eval")
    os.makedirs(os.path.join(out, "per_experiment")), os.makedirs(os.path.join(out, "logits"))
    order = {ph: [r[0] for r in rows if r[2] == ph] for ph in pm.PHASES}
    json.dump(order, open(os.path.join(out, "order.json"), "w"))
    rng = np.random.default_rng(11)
    for name, strength in (("00_dryrun_audioset_zeroshot", 0.0), ("02_prod_processing_trainer_unfrozen", 0.8), ("39_prod_hpss_focal", 1.6)):
        lg = {}
        for ph in pm.PHASES:
            r = [x for x in rows if x[2] == ph]
            z = rng.normal(size=(len(r), 2)).astype(np.float32)
            z[:, 1] += np.array([strength * lab[x[1]] for x in r], dtype=np.float32)
            lg[ph] = z
        lg["val"] = np.zeros((4, 2), np.float32)
        np.savez_compressed(os.path.join(out, "logits", name + ".npz"), **lg)
        json.dump(dict(experiment=name, status="ok", physionet22_val=dict(auroc=0.9)), open(os.path.join(out, "per_experiment", name + ".json"), "w"))
    import pandas as pd
    pm.N_BOOT = 150  # speed
    pm.cmd_eval(argparse.Namespace(out_dirs=[tmp], db=DB, out=os.path.join(tmp, "res"), all_ci=False))
    df = pd.read_csv(os.path.join(tmp, "res", "phase_results.csv")).set_index("experiment")
    assert len(df) == 3
    for exp, r in df.iterrows():
        assert abs(r.mean_triage_auroc - (r.phase_1_triage_all_auroc + r.phase_2_triage_all_auroc) / 2) < 1e-12
        assert r.mean_triage_lo <= r.mean_triage_auroc <= r.mean_triage_hi
    top = df.loc["39_prod_hpss_focal"]
    assert top.mean_triage_diff_vs_base > 0 and top.mean_triage_diff_vs_raw > top.mean_triage_diff_vs_base
    assert "mean_triage_diff_vs_base" not in df.loc["02_prod_processing_trainer_unfrozen"] or np.isnan(df.loc["02_prod_processing_trainer_unfrozen"].mean_triage_diff_vs_base)
    assert top.mean_triage_diff_vs_base_lo <= top.mean_triage_diff_vs_base <= top.mean_triage_diff_vs_base_hi


def test_cmd_challenge_on_fabricated_outputs():
    import argparse, json, tempfile
    import pandas as pd
    tmp = tempfile.mkdtemp()
    rng = np.random.default_rng(2)
    # a challenge patient_scores file in the layout the pipeline writes
    rows = []
    for coh, n, insts in (("physionet22_val", 60, ["", ""]), ("phase_1", 80, ["WC2023", "WVU"]), ("phase_2", 120, ["OAUTH", "KARDIO"])):
        for i in range(n):
            y = int(rng.random() < 0.4)
            e = np.nan if (coh != "physionet22_val" and rng.random() < 0.7) else float(y)
            rows.append(dict(cohort=coh, patient_id=f"h{coh}{i}", label=y if coh == "physionet22_val" or rng.random() > 0.1 else np.nan,
                             echo=e if coh != "physionet22_val" else np.nan, echo_murmur=np.nan, institution=insts[i % 2],
                             score=float(rng.normal() + 1.5 * y) if rng.random() > 0.05 else np.nan, native=float(rng.random() < 0.5)))
    d = pd.DataFrame(rows)
    os.makedirs(os.path.join(tmp, "challenge_eval"))
    d.to_csv(os.path.join(tmp, "challenge_eval", "patient_scores_80_cmp_cued_acoustics.csv"), index=False)
    pm.N_BOOT = 100
    pm.cmd_challenge(argparse.Namespace(out_dirs=[tmp], out=os.path.join(tmp, "res")))
    ch = pd.read_csv(os.path.join(tmp, "res", "phase_challenge_results.csv"))
    sub = ch[(ch.set == "phase_1") & (ch.standard == "triage") & (ch.institution == "all") & (ch.score == "score")].iloc[0]
    g = d[(d.cohort == "phase_1") & d.label.notna()]
    sc = g.score.fillna(d.score.min() - 1)
    assert abs(sub.auroc - pm.auc(g.label.astype(int), sc)) < 1e-12 and sub.lo <= sub.auroc <= sub.hi
    assert (ch.set == "physionet22_val").any() and set(ch.score) == {"score", "native"}


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
