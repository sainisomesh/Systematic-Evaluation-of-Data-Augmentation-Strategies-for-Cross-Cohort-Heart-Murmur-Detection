"""Secondary patient metrics from the saved v3 scores. No model inference."""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import average_precision_score

import phase_metrics as pm

ROOT = Path(__file__).resolve().parents[1]
N_BOOT = pm.N_BOOT
THRESHOLD = 0.5
VAL = "circor/murmur/all"
METRICS = ("auroc", "auprc", "f1", "sensitivity", "specificity")
BASE = "02_prod_processing_trainer_unfrozen"
TOP = "39_prod_hpss_focal"
RAW = "00_dryrun_audioset_zeroshot"
TRIAGE = tuple(f"{phase}/triage/all" for phase in pm.PHASES)


def boot_counts(n, draws=N_BOOT):
    rng = np.random.default_rng(pm.SEED)
    return np.array([np.bincount(rng.integers(n, size=n), minlength=n)
                     for _ in range(draws)], dtype=np.int16)


def metric_draws(y, score, positive_call, counts):
    """One row per draw. Group ties before computing the ROC and PR steps."""
    order = np.argsort(-score, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(score[order]) != 0), len(y) - 1]
    pos = y[order].astype(bool)
    weights = counts[:, order]
    cum_pos = np.cumsum(weights * pos, axis=1, dtype=np.int32)[:, ends]
    cum_total = np.cumsum(weights, axis=1, dtype=np.int32)[:, ends]
    cum_neg = cum_total - cum_pos
    tp = counts[:, (y == 1) & positive_call].sum(axis=1)
    fp = counts[:, (y == 0) & positive_call].sum(axis=1)
    p, n = cum_pos[:, -1], cum_neg[:, -1]
    dpos = np.diff(cum_pos, axis=1, prepend=0)
    dneg = np.diff(cum_neg, axis=1, prepend=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        auroc = ((cum_pos - 0.5 * dpos) * dneg).sum(axis=1) / (p * n)
        precision = np.divide(cum_pos, cum_total, out=np.zeros_like(cum_pos, dtype=float), where=cum_total > 0)
        auprc = (precision * dpos).sum(axis=1) / p
        metrics = np.column_stack((auroc, auprc, 2 * tp / (p + tp + fp), tp / p, (n - fp) / n))
    metrics[(p == 0) | (n == 0)] = np.nan
    return metrics


def summarize(y, score, call, draws):
    samples = metric_draws(y, score, call, draws)
    point = metric_draws(y, score, call, np.ones((1, len(y)), dtype=np.int16))[0]
    tp = int(np.count_nonzero((y == 1) & call))
    fp = int(np.count_nonzero((y == 0) & call))
    p = int(y.sum())
    base = dict(n_pos=p, n_neg=len(y) - p, tp=tp, fp=fp, fn=p-tp, tn=len(y)-p-fp)
    return dict(base, **intervals(point, samples))


def intervals(point, samples):
    valid = np.isfinite(samples[:, 0])
    lo, hi = (np.percentile(samples[valid], [2.5, 97.5], axis=0) if valid.any()
              else np.full((2, len(METRICS)), np.nan))
    return dict(resamples=len(samples), kept=int(valid.sum()),
                **{key: float(v) for name, a, b, c in zip(METRICS, point, lo, hi)
                   for key, v in ((name, a), (name + "_lo", b), (name + "_hi", c))})


def load_circor(db, ids):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        rows = con.execute("SELECT uuid, patient_id, has_murmur FROM audio_info WHERE project_name='physionet22'").fetchall()
    meta = {key: (pid, label) for key, pid, label in rows}
    labs = {}
    pids = []
    for key in ids:
        pid, label = meta[key]
        labs[pid] = label
        pids.append(pid)
    if len(ids) != 639 or len(labs) != 189 or sum(labs.values()) != 33 or len(set(ids)) != len(ids):
        raise ValueError("CirCor validation roster differs from the study split")
    return pids, np.array(list(labs.values()), dtype=int)


def circor_scores(logits, pids):
    probs = softmax(logits, axis=1)[:, 1]
    by = {}
    for pid, prob in zip(pids, probs, strict=True):
        by.setdefault(pid, []).append(float(prob))
    return np.array([np.mean(sorted(scores, reverse=True)[:2]) for scores in by.values()])


def load_ast(db, runs, reference):
    files, patients = pm.load_frozen(str(db))
    orders = [json.loads(path.read_text()) for path in sorted(runs.glob("eval-*/**/order.json"))]
    if not orders or any(order != orders[0] for order in orders):
        raise ValueError("Saved model batches disagree on recording order")
    order = orders[0]
    pids, y = load_circor(db, order["val"])
    sets = {}
    for path in sorted(runs.glob("eval-*/**/logits/*.npz")):
        model = path.stem
        if model in sets:
            raise ValueError(f"Duplicate logits for {model}")
        meta = json.loads((path.parents[1] / "per_experiment" / (model + ".json")).read_text())
        if meta["status"] != "ok":
            raise ValueError(f"Evaluation failed for {model}")
        with np.load(path) as z:
            if any(z[key].shape != (len(order[key]), 2) or not np.isfinite(z[key]).all()
                   for key in ("val", *pm.PHASES)):
                raise ValueError(f"Wrong logits for {model}")
            circor = circor_scores(z["val"], pids)
            ext = {pid: s for ph in pm.PHASES for pid, s in pm.patient_scores(z[ph], order[ph], files).items()}
        if set(ext) != set(patients.index):
            raise ValueError(f"Evaluation roster differs for {model}")
        if not np.isclose(pm.auc(y, circor), meta["physionet22_val"]["auroc"]) or not np.isclose(
                average_precision_score(y, circor), meta["physionet22_val"]["auprc"]):
            raise ValueError(f"CirCor scores disagree with saved metrics for {model}")
        model_sets = pm.sets_for(patients, ext)
        for key, (label, score) in model_sets.items():
            expected = reference.loc[model, key.replace("/", "_") + "_auroc"]
            if not np.isclose(pm.auc(label, score), expected, equal_nan=True):
                raise ValueError(f"AUROC disagrees with the prior offline analysis for {model} {key}")
        sets[model] = {VAL: (y, circor), **model_sets}
    if set(sets) != set(reference.index):
        raise ValueError("Saved logits do not cover the published sweep")
    return sets


def load_challenge(runs, reference):
    sets = {}
    reference = reference[reference.score == "score"].set_index(["entry", "set", "standard", "institution"])
    for path in sorted(runs.glob("challenge/**/patient_scores.csv")):
        model = path.parent.name
        data = pd.read_csv(path)
        if (data.duplicated(["cohort", "patient_id"]).any() or
                not np.isfinite(data.score).all() or not data.native.isin([0, 1]).all()):
            raise ValueError(f"Incomplete Challenge predictions for {model}")
        sets[model] = {}
        for cohort, group in data.groupby("cohort"):
            columns = (("murmur", "label"),) if cohort == "physionet22_val" else (
                ("triage", "label"), ("echo", "echo"), ("echo_murmur", "echo_murmur"))
            for standard, column in columns:
                labelled = group[group[column].notna()]
                parts = [("all", labelled)]
                if cohort != "physionet22_val":
                    parts.extend(labelled.groupby("institution"))
                for site, part in parts:
                    if not len(part):
                        continue
                    y, score = part[column].to_numpy(int), part.score.to_numpy()
                    if (model, cohort, standard, site) in reference.index:
                        expected = reference.loc[(model, cohort, standard, site), "auroc"]
                        if not np.isclose(pm.auc(y, score), expected):
                            raise ValueError(f"AUROC disagrees with prior analysis for {model} {cohort} {standard} {site}")
                    key = VAL if cohort == "physionet22_val" else f"{cohort}/{standard}/{site}"
                    sets[model][key] = (y, score, part.native.to_numpy(bool))
    if set(sets) != set(reference.index.get_level_values("entry")):
        raise ValueError("Saved scores do not cover both Challenge entries")
    return sets


def evaluate(ast, challenge):
    rows = []
    counts = {}
    for model, sets in {**ast, **challenge}.items():
        for key, (y, score, *native) in sets.items():
            if len(y) not in counts:
                counts[len(y)] = boot_counts(len(y))
            calls = {"native": native[0]} if native else {"default_0.5": score >= THRESHOLD}
            for rule, call in calls.items():
                cohort, standard, site = key.split("/")
                meta = dict(experiment=model, cohort=cohort, standard=standard, site=site, rule=rule,
                            threshold=THRESHOLD if rule == "default_0.5" else np.nan)
                rows.append(dict(meta, **summarize(y, score, call, counts[len(y)])))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "data/phases_circor.db")
    parser.add_argument("--runs", type=Path, default=ROOT / "results/kaggle_phases")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--reference", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ref = pd.read_csv(args.reference / "phase_results.csv").set_index("experiment")
    ch = pd.read_csv(args.reference / "phase_challenge_results.csv")
    ast = load_ast(args.db, args.runs, ref)
    challenge = load_challenge(args.runs, ch)
    rows = evaluate(ast, challenge)
    rows.to_csv(args.out / "screening_metrics.csv", index=False)
    print(f"{len(rows)} aggregate rows for {len(ast)} AST models and {len(challenge)} Challenge entries")


if __name__ == "__main__":
    main()
