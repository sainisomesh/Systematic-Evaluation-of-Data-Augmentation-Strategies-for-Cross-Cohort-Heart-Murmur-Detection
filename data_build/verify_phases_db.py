"""Verify the database and the frozen evaluation pool."""
import importlib.util
import os
import sqlite3
import sys

REL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
db = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REL, "data", "phases_circor.db"))
sys.path.insert(0, REL)
spec = importlib.util.spec_from_file_location("test_phases", os.path.join(REL, "tests", "test_phases.py"))
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)
tp.DB = db
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
for project, n, pat in con.execute("SELECT project_name, COUNT(*), COUNT(DISTINCT patient_id) FROM audio_info GROUP BY 1 ORDER BY 1"):
    print(f"  {project}: {n} recordings, {pat} patients")
missing = con.execute("SELECT COUNT(*) FROM audio_info a LEFT JOIN audio_raw_zstd b ON a.uuid = b.uuid WHERE b.uuid IS NULL").fetchone()[0]
con.close()
if missing:
    sys.exit(f"{missing} rows have no audio")
tp.test_database_cleaning_and_pool_invariants()
print("  cleaning and pool invariants: ok")
tp.test_database_frozen_digests_and_circor_split()
print("  frozen digests, recording hashes and CirCor split: ok")
print("The phases database is as published.")
