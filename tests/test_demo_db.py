"""Tests for the synthetic database."""
import importlib.util
import os
import sqlite3
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import unified_murmur_pipeline as ump  # noqa: E402


def _make(tmp):
    sp = importlib.util.spec_from_file_location("make_demo_db", os.path.join(ROOT, "data_build", "make_demo_db.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    out = os.path.join(tmp, "demo.db")
    sys.argv = ["make_demo_db.py", "--out", out]
    m.main()
    return out


def test_demo_database_loads_in_the_pipeline_and_splits_like_the_real_one():
    with tempfile.TemporaryDirectory() as tmp:
        db = _make(tmp)
        assert ump._ph_is_phases_db(db)
        load = ump._ph_load(db, verify=False)  # the digests of the real database do not apply to the demo
        P = load["P"]
        assert len(P) == 64 and set(P.phase) == {"phase_1", "phase_2"}
        assert len(load["rows"]) == 320
        train, val = ump.build_records(db)
        assert len(train) + len(val) == 120 and len({r[2] for r in val}) >= 4
        score = {q: float(np.random.default_rng(abs(hash(q)) % 2 ** 32).random()) for q in P.index}
        m = ump._ph_metric_sets(P, score)
        assert "phase_1/triage/all" in m and "phase_2/triage/KARDIO" in m
        # the digests of the demo differ from the frozen digests of the real database, so a real run would refuse it
        try:
            ump._ph_load(db, verify=True)
            raise AssertionError("a demo database must not pass the frozen-digest check of the real one")
        except RuntimeError:
            pass


def test_demo_database_is_synthetic_and_small():
    with tempfile.TemporaryDirectory() as tmp:
        db = _make(tmp)
        con = sqlite3.connect(db)
        assert "synthetic" in dict(con.execute("SELECT key, value FROM dataset_info"))["kind"]
        assert os.path.getsize(db) < 150e6
        con.close()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
