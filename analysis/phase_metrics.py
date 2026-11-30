"""Calculate patient AUROCs and bootstrap intervals from scoring outputs."""
import argparse
import glob
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

N_BOOT, SEED, MIN_POS = 2000, 20261121, 10
PHASES = ("phase_1", "phase_2")
INST = {"WC2023": "WC2023", "WVU": "WVU", "OBAFEMI_AWOLOWO_UNIVERSITY_AND_TEACHING_HOSPITALS": "OAUTH", "KARDIOZENTRUM": "KARDIO"}
STANDARDS = (("triage", "label_triage"), ("echo", "label_echo"), ("echo_murmur", "label_echo_murmur"))
RMS_SILENT = 5e-4


def auc(y, s):
    """Rank AUROC with ties averaged (equals sklearn.metrics.roc_auc_score)."""
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_auc(y, s, n=N_BOOT, seed=SEED, s2=None):
    """-> dict(auroc, lo, hi, n_pos, n_neg, skipped, reliable); with s2 also the paired difference s - s2 (same resamples)."""
    y, s = np.asarray(y, int), np.asarray(s, float)
    out = dict(auroc=auc(y, s), n_pos=int(y.sum()), n_neg=int(len(y) - y.sum()))
    rng = np.random.default_rng(seed)
    vals, diffs, skipped = [], [], 0
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        yb = y[i]
        if yb.sum() == 0 or yb.sum() == len(yb):
            skipped += 1
            continue
        a = auc(yb, s[i])
        vals.append(a)
        if s2 is not None:
            diffs.append(a - auc(yb, np.asarray(s2)[i]))
    out.update(lo=float(np.percentile(vals, 2.5)) if vals else float("nan"), hi=float(np.percentile(vals, 97.5)) if vals else float("nan"),
               skipped=skipped, reliable=bool(out["n_pos"] >= MIN_POS and out["n_neg"] >= MIN_POS))
    if s2 is not None:
        out.update(diff=out["auroc"] - auc(y, s2), diff_lo=float(np.percentile(diffs, 2.5)), diff_hi=float(np.percentile(diffs, 97.5)))
    return out


def boot_mean(parts, parts2=None, n=N_BOOT, seed=SEED):
    """Bootstrap the unweighted mean of the phase AUROCs. Reuse patient draws for paired comparisons."""
    rng = np.random.default_rng(seed)
    point = float(np.mean([auc(y, s) for y, s in parts]))
    vals, diffs, skipped = [], [], 0
    for _ in range(n):
        a, b, ok = [], [], True
        for k, (y, s) in enumerate(parts):
            i = rng.integers(0, len(y), len(y))
            yb = np.asarray(y)[i]
            if yb.sum() == 0 or yb.sum() == len(yb):
                ok = False
                continue
            a.append(auc(yb, np.asarray(s)[i]))
            if parts2 is not None:
                b.append(auc(yb, np.asarray(parts2[k][1])[i]))
        if not ok:
            skipped += 1
            continue
        vals.append(np.mean(a))
        if parts2 is not None:
            diffs.append(np.mean(a) - np.mean(b))
    out = dict(mean=point, lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)), skipped=skipped)
    if parts2 is not None:
        d0 = point - float(np.mean([auc(y, s) for y, s in parts2]))
        out.update(diff=d0, diff_lo=float(np.percentile(diffs, 2.5)), diff_hi=float(np.percentile(diffs, 97.5)))
    return out


def load_frozen(db):
    con = sqlite3.connect("file:" + db + "?mode=ro", uri=True)
    f = pd.read_sql("SELECT * FROM phase_files", con)
    p = pd.read_sql("SELECT * FROM phase_patients", con).set_index("patientId")
    con.close()
    return f, p[(p.analysis == 1) & (p.in_pool == 1)]


def patient_scores(logits, uuids, files, drop_silent=False):
    """{patient: mean of the two highest recording probabilities}; optionally without near-silent recordings."""
    prob = 1.0 / (1.0 + np.exp(logits[:, 0].astype(np.float64) - logits[:, 1].astype(np.float64)))
    fi = files.set_index("uuid").loc[uuids]
    by = {}
    for pid, pr, silent in zip(fi.patientId, prob, fi.flag_near_silent):
        if drop_silent and silent:
            continue
        by.setdefault(pid, []).append(float(pr))
    return {q: float(np.mean(sorted(v, reverse=True)[:2])) for q, v in by.items()}


def sets_for(P, score, ids=None):
    """{ 'phase_1/triage/all': (y, s) , ... } for every phase x standard x institution with at least one patient."""
    out = {}
    for ph in PHASES:
        Q = P[(P.phase == ph) & P.index.isin(set(score))]
        if ids is not None:
            Q = Q[Q.index.isin(ids)]
        for std, col in STANDARDS:
            Qs = Q[Q[col].notna()]
            if len(Qs):
                out[f"{ph}/{std}/all"] = (Qs[col].values.astype(int), np.array([score[q] for q in Qs.index]))
                for inst, short in INST.items():
                    Qi = Qs[Qs.institution == inst]
                    if len(Qi):
                        out[f"{ph}/{std}/{short}"] = (Qi[col].values.astype(int), np.array([score[q] for q in Qi.index]))
    return out


def find(dirs, pattern):
    hits = []
    for d in dirs:
        hits += glob.glob(os.path.join(d, "**", pattern), recursive=True)
    return sorted(hits)


def cmd_eval(a):
    files, P = load_frozen(a.db)
    order = None
    for fp in find(a.out_dirs, "order.json"):
        o = json.load(open(fp))
        if order is None:
            order = o
        elif o["phase_1"] != order["phase_1"] or o["phase_2"] != order["phase_2"]:
            sys.exit("the kernels scored different recordings (order.json differs)")
    if order is None:
        sys.exit("no order.json found")
    scored = {}
    for fp in find(a.out_dirs, "*.npz"):
        exp = os.path.basename(fp)[:-4]
        meta_fp = [m for m in find(a.out_dirs, exp + ".json") if "per_experiment" in m]
        meta = json.load(open(meta_fp[0])) if meta_fp else {}
        z = np.load(fp)
        score, score_strict = {}, {}
        for ph in PHASES:
            if z[ph].shape[0] != len(order[ph]):
                sys.exit(f"{exp}: {ph} has {z[ph].shape[0]} logits, order.json lists {len(order[ph])}")
            score.update(patient_scores(z[ph], order[ph], files))
            score_strict.update(patient_scores(z[ph], order[ph], files, drop_silent=True))
        if set(score) != set(P.index):
            sys.exit(f"{exp}: scored patients differ from the frozen pool")
        scored[exp] = (meta, sets_for(P, score), sets_for(P, score_strict))
    TRI = ("phase_1/triage/all", "phase_2/triage/all")
    ECH = ("phase_1/echo/all", "phase_2/echo/all")
    ref = {name: scored.get(exp) for name, exp in (("base", "02_prod_processing_trainer_unfrozen"), ("raw", "00_dryrun_audioset_zeroshot"))}
    rows = []
    for exp, (meta, S, S2) in sorted(scored.items()):
        row = dict(experiment=exp, circor_val_auroc=(meta.get("physionet22_val") or {}).get("auroc", np.nan), status=meta.get("status", ""))
        for k, (y, s) in S.items():
            name = k.replace("/", "_")
            headline = k.endswith("/all") and not k.split("/")[1] == "echo_murmur"
            b = boot_auc(y, s) if (headline or a.all_ci) else dict(auroc=auc(y, s), lo=np.nan, hi=np.nan, n_pos=int(y.sum()), n_neg=int(len(y) - y.sum()), reliable=False)
            row.update({f"{name}_auroc": b["auroc"], f"{name}_lo": b["lo"], f"{name}_hi": b["hi"], f"{name}_n_pos": b["n_pos"], f"{name}_n_neg": b["n_neg"]})
            if k in S2:
                row[f"{name}_strict_auroc"] = auc(*S2[k])
        for label, keys in (("triage", TRI), ("echo", ECH)):
            if all(k in S for k in keys):
                parts = [S[k] for k in keys]
                bm = boot_mean(parts)
                row.update({f"mean_{label}_auroc": bm["mean"], f"mean_{label}_lo": bm["lo"], f"mean_{label}_hi": bm["hi"]})
                if all(k in S2 for k in keys):
                    row[f"mean_{label}_strict_auroc"] = float(np.mean([auc(*S2[k]) for k in keys]))
                for rname, r in ref.items():
                    if r is not None and exp != {"base": "02_prod_processing_trainer_unfrozen", "raw": "00_dryrun_audioset_zeroshot"}[rname] and all(k in r[1] for k in keys):
                        bd = boot_mean(parts, [r[1][k] for k in keys])
                        row.update({f"mean_{label}_diff_vs_{rname}": bd["diff"], f"mean_{label}_diff_vs_{rname}_lo": bd["diff_lo"], f"mean_{label}_diff_vs_{rname}_hi": bd["diff_hi"]})
        rows.append(row)
        print("scored", exp, flush=True)
    df = pd.DataFrame(rows).sort_values("experiment")
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "phase_results.csv"), index=False)
    print(f"wrote {len(df)} models to {a.out}/phase_results.csv")


def cmd_challenge(a):
    rows = []
    files = find(a.out_dirs, "patient_scores_*.csv") + find(a.out_dirs, "patient_scores.csv")  # two layouts: patient_scores_<entry>.csv and <entry>/patient_scores.csv
    for fp in sorted(set(files)):
        base = os.path.basename(fp)
        name = base[len("patient_scores_"):-4] if base != "patient_scores.csv" else os.path.basename(os.path.dirname(fp))
        d = pd.read_csv(fp)
        for kind in ("score", "native"):
            for cohort, g in d.groupby("cohort"):
                if cohort == "physionet22_val":
                    b = boot_auc(g.label.astype(int), g[kind].fillna(g[kind].min() - 1))
                    rows.append(dict(entry=name, score=kind, set="physionet22_val", standard="murmur", institution="all", **b))
                    continue
                for std, col in (("triage", "label"), ("echo", "echo")):
                    gs = g[g[col].notna()]
                    sc = gs[kind].fillna(d[kind].min() - 1)
                    for inst, gi in [("all", gs)] + list(gs.groupby("institution")):
                        if len(gi) and gi[col].nunique() == 2:
                            b = boot_auc(gi[col].astype(int), sc.loc[gi.index])
                            rows.append(dict(entry=name, score=kind, set=cohort, standard=std, institution=inst, **b))
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "phase_challenge_results.csv"), index=False)
    counts = {}
    for path in find(a.out_dirs, "results_*_cmp_*.json"):
        with open(path) as handle:
            entry = json.load(handle)
        if entry.get("smoke") or entry.get("status") != "SUCCESS" or not entry.get("phase_complete"):
            continue
        name = os.path.basename(path)[len("results_"):-len(".json")]
        counts[name] = {
            "phase_patients_scored": entry["phase_patients_scored"],
            "phase_1_edge_zeros_trimmed": entry["phase_1"]["recordings_edge_zeros_trimmed"],
            "phase_2_edge_zeros_trimmed": entry["phase_2"]["recordings_edge_zeros_trimmed"],
            "phase_2_recordings_excluded": entry["phase_2"].get("recordings_excluded", 0),
        }
    if counts:
        with open(os.path.join(a.out, "phase_challenge_counts.json"), "w") as handle:
            json.dump(counts, handle, indent=2, sort_keys=True)
            handle.write("\n")
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval", "challenge"])
    ap.add_argument("--out-dirs", nargs="+", required=True)
    ap.add_argument("--db", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "phases_circor.db"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
    ap.add_argument("--all-ci", action="store_true", help="eval: bootstrap every set (default: only phase x triage/echo overall)")
    a = ap.parse_args()
    {"eval": cmd_eval, "challenge": cmd_challenge}[a.cmd](a)
