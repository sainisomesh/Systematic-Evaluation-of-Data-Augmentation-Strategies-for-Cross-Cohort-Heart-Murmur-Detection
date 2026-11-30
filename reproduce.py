"""Set up and run the paper experiments."""

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import venv
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
RUN_DIR = os.path.join(ROOT, "results_reproduced")
VENV_DIR = os.path.join(ROOT, ".venv")
PIPELINE = os.path.join(ROOT, "unified_murmur_pipeline.py")

ZENODO_RECORD = "24699776"  # Published CirCor and ICBHI Zenodo version (doi:10.5281/zenodo.24699776).
DB_NAME = "phases_circor.db"  # PhysioNet22 + Phase 1 + Phase 2; built by data_build/build_phases_db.py
PUBLIC_DB = "circor.db"
NOISE_ZIP = "ICBHI_noise.zip"
FILES = {
    PUBLIC_DB: (469807104, "d94809ffadb13ca4ca0f3b6b0c9a62a3"),
    DB_NAME: (3342229504, "2453f4709228a798c9b070ea64e57eb7"),
    NOISE_ZIP: (91983966, "0e774dd91e1155e92f3cd73995495078"),
}
NOISE_FILES = 174
TORCH_VERSION = "2.10.0"
MIN_FREE_GB_TRAIN = 45  # checkpoints of all experiments during training
SSL_CONTEXT = None


def log(msg):
    print(msg, flush=True)


def fail(msg):
    print(f"Error: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def run(cmd, **kwargs):
    log("$ " + " ".join(cmd))
    result = subprocess.run(cmd, **kwargs)
    if result.returncode != 0:
        fail(f"command failed with exit code {result.returncode}: {' '.join(cmd)}")


def check_system(min_free_gb=12):
    if not (3, 12) <= sys.version_info[:2] <= (3, 14):
        fail(f"Python 3.12 to 3.14 is required (found {platform.python_version()}); "
             "the pinned packages in requirements.txt are available for these versions.")
    if platform.system() == "Darwin" and platform.machine() == "x86_64":
        fail(f"PyTorch {TORCH_VERSION} is not available for Intel (x86_64) Python on macOS. "
             "Use an arm64 Python on Apple silicon, or Linux or Windows with an NVIDIA GPU.")
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    log(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}, {free_gb:.0f} GB free")
    if free_gb < min_free_gb:
        fail(f"at least {min_free_gb} GB of free disk space is needed (data, environment and outputs).")


def venv_python():
    if os.environ.get("REPRO_PYTHON"):
        return os.environ["REPRO_PYTHON"]
    sub = "Scripts" if os.name == "nt" else "bin"
    exe = "python.exe" if os.name == "nt" else "python"
    return os.path.join(VENV_DIR, sub, exe)


def has_nvidia_gpu():
    return shutil.which("nvidia-smi") is not None and subprocess.run(
        ["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def setup_environment():
    py = venv_python()
    if os.environ.get("REPRO_PYTHON"):
        log(f"Using existing interpreter {py}")
        return py
    marker = os.path.join(VENV_DIR, ".installed")
    if os.path.exists(marker):
        log("Environment already set up (.venv)")
        return py
    log("Creating environment in .venv")
    try:
        venv.create(VENV_DIR, with_pip=True, clear=os.path.exists(VENV_DIR))
    except Exception as e:
        fail(f"could not create the environment ({e}). On Debian or Ubuntu, install python3-venv first.")
    run([py, "-m", "pip", "install", "--upgrade", "pip"])
    torch_cmd = [py, "-m", "pip", "install", f"torch=={TORCH_VERSION}", f"torchaudio=={TORCH_VERSION}"]
    if platform.system() == "Windows" and has_nvidia_gpu():
        torch_cmd += ["--index-url", "https://download.pytorch.org/whl/cu128"]
    run(torch_cmd)
    run([py, "-m", "pip", "install", "-r", os.path.join(ROOT, "requirements.txt")])
    with open(marker, "w") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    return py


def make_ssl_context(py):
    """Use the certifi bundle, since some Python installations ship without root certificates."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    out = subprocess.run([py, "-c", "import certifi; print(certifi.where())"], capture_output=True, text=True)
    cafile = out.stdout.strip()
    if out.returncode == 0 and os.path.exists(cafile):
        return ssl.create_default_context(cafile=cafile)
    return ssl.create_default_context()


def zenodo_files(latest=False):
    if not ZENODO_RECORD:
        return {}
    url = f"https://zenodo.org/api/records/{ZENODO_RECORD}" + ("/versions/latest" if latest else "")
    try:
        with urllib.request.urlopen(url, timeout=60, context=SSL_CONTEXT) as resp:
            record = json.load(resp)
    except (urllib.error.URLError, TimeoutError) as e:
        log(f"Could not read the Zenodo record ({e}).")
        return {}
    return {f["key"]: (f["links"]["self"], f["size"], f["checksum"].split(":", 1)[1])
            for f in record.get("files", [])}


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest, size, md5, retries=5):
    partial = dest + ".part"
    for attempt in range(1, retries + 1):
        start = os.path.getsize(partial) if os.path.exists(partial) else 0
        if start > size:
            os.remove(partial)
            start = 0
        if start == size:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
        try:
            with urllib.request.urlopen(req, timeout=120, context=SSL_CONTEXT) as resp:
                mode = "ab" if start and resp.status == 206 else "wb"
                done = start if mode == "ab" else 0
                with open(partial, mode) as out:
                    last = time.time()
                    while True:
                        chunk = resp.read(1 << 22)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 10:
                            log(f"  {os.path.basename(dest)}: {100 * done / size:.0f}% of {size / 1e9:.2f} GB")
                            last = time.time()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            log(f"  download interrupted ({e}); retry {attempt}/{retries}")
            time.sleep(min(60, 5 * attempt))
    if not os.path.exists(partial) or os.path.getsize(partial) != size:
        fail(f"could not download {os.path.basename(dest)}. Run the command again to resume.")
    if md5sum(partial) != md5:
        os.remove(partial)
        fail(f"{os.path.basename(dest)} failed the pinned checksum. Run the command again.")
    os.replace(partial, dest)


def fetch_data(need_noise, need_phases):
    os.makedirs(DATA_DIR, exist_ok=True)
    internal = os.path.join(DATA_DIR, DB_NAME)
    if need_phases and not os.path.isfile(internal):
        fail(f"External evaluation requires an internally approved {DB_NAME} in {DATA_DIR}.")
    name = DB_NAME if os.path.isfile(internal) else PUBLIC_DB
    dest = os.path.join(DATA_DIR, name)
    expected = FILES[name]
    if not os.path.isfile(dest) and name == PUBLIC_DB and ZENODO_RECORD:
        remote = zenodo_files()
        if name not in remote:
            fail(f"{name} is missing from the configured CirCor Zenodo record.")
        url, size, md5 = remote[name]
        if (size, md5) != expected:
            fail(f"Zenodo reports an unexpected checksum or size for {name}.")
        download(url, dest, size, expected[1])
    if not os.path.isfile(dest):
        fail(f"Place the CirCor-only {PUBLIC_DB} from the Zenodo deposit in {DATA_DIR}.")
    log(f"Checking {name}")
    if (os.path.getsize(dest), md5sum(dest)) != expected:
        fail(f"{name} does not match the pinned size and checksum.")
    if need_noise:
        noise_dir = os.path.join(DATA_DIR, "ICBHI_noise")
        wav_count = sum(f.endswith(".wav") for f in os.listdir(noise_dir)) if os.path.isdir(noise_dir) else 0
        if wav_count != NOISE_FILES:
            noise_zip = os.path.join(DATA_DIR, NOISE_ZIP)
            if not os.path.isfile(noise_zip) and ZENODO_RECORD:
                remote = zenodo_files()
                if NOISE_ZIP not in remote:
                    fail(f"{NOISE_ZIP} is missing from the configured Zenodo record.")
                url, size, md5 = remote[NOISE_ZIP]
                if (size, md5) != FILES[NOISE_ZIP]:
                    fail(f"Zenodo reports an unexpected checksum or size for {NOISE_ZIP}.")
                download(url, noise_zip, size, md5)
            if not os.path.isfile(noise_zip):
                fail(f"Place {NOISE_ZIP} from the Zenodo deposit in {DATA_DIR} or the {NOISE_FILES} respiratory WAV files in {noise_dir}.")
            if (os.path.getsize(noise_zip), md5sum(noise_zip)) != FILES[NOISE_ZIP]:
                fail(f"{NOISE_ZIP} does not match the pinned size and checksum.")
            with zipfile.ZipFile(noise_zip) as zf:
                zf.extractall(DATA_DIR)
            if sum(f.endswith(".wav") for f in os.listdir(noise_dir)) != NOISE_FILES:
                fail(f"Expected {NOISE_FILES} .wav files in {noise_dir}.")
    return dest


def validate_data(py, database):
    if os.path.basename(database) == DB_NAME:
        log("Verifying the phases database")
        run([py, os.path.join(ROOT, "data_build", "verify_phases_db.py"), database])


def report_device(py):
    code = ("import torch; print('CUDA GPU: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() "
            "else 'Apple GPU (MPS)' if torch.backends.mps.is_available() else 'CPU only')")
    out = subprocess.run([py, "-c", code], capture_output=True, text=True)
    log(f"Device: {out.stdout.strip() or out.stderr.strip()}")


def stream(cmd, log_path, cwd):
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            fh.write(line)
        proc.wait()
    return proc.returncode


def train_all(py, database):
    os.makedirs(RUN_DIR, exist_ok=True)
    with open(os.path.join(ROOT, "results", "experiment_lineup.csv"), newline="") as handle:
        experiments = [row["experiment"] for row in csv.DictReader(handle) if row["model_sha256"]]
    cmd = [py, PIPELINE, "--db_path", database, "--noise_dir",
           os.path.join(DATA_DIR, "ICBHI_noise"), "--run_suite", "--run_only", *experiments]
    log(f"Training {len(experiments)} configurations in {RUN_DIR}")
    rc = stream(cmd, os.path.join(RUN_DIR, "run.log"), RUN_DIR)
    if rc != 0:
        fail(f"training finished with exit code {rc}; run the command again to resume.")


def evaluate(py, weights, retrained):
    out = os.path.join(RUN_DIR, "phases_eval")
    os.makedirs(out, exist_ok=True)
    cmd = [py, PIPELINE, "--phases_eval", "--db_path", os.path.join(DATA_DIR, DB_NAME), "--weights_root", weights, "--eval_out", out]
    if retrained:
        cmd.append("--eval_retrained")
    log(f"Scoring the saved weights in {weights} on the CirCor validation split, Phase 1 and Phase 2 (log: {out}/run.log)")
    rc = stream(cmd, os.path.join(out, "run.log"), ROOT)
    compare_evaluation(out)
    if rc != 0:
        fail(f"Evaluation failed. See {out}/run.log.")


def compare_evaluation(out):
    path = os.path.join(out, "phases_eval_summary.csv")
    ref_path = os.path.join(ROOT, "results", "phase_results.csv")
    if not os.path.exists(path):
        log("No results to compare yet.")
        return
    if not os.path.exists(ref_path):
        log(f"Reference table {ref_path} not found; results are in {path}")
        return
    ref = {r["experiment"]: r for r in csv.DictReader(open(ref_path))}
    rows, worst = [], 0.0
    for r in csv.DictReader(open(path)):
        if r["status"] != "ok" or r["experiment"] not in ref:
            continue
        row = {"experiment": r["experiment"]}
        for col in r:
            if not col.endswith("_auroc") or col.startswith("physionet22"):
                continue
            theirs = ref[r["experiment"]].get(col)
            if r[col] in ("", None) or theirs in ("", None):
                continue
            a, b = 100 * float(r[col]), 100 * float(theirs)
            row[col + "_reference"], row[col + "_reproduced"] = round(b, 2), round(a, 2)
            worst = max(worst, abs(a - b))
        if r.get("physionet22_val_auroc") not in ("", None) and ref[r["experiment"]].get("circor_val_auroc") not in ("", None):
            row["circor_val_reference"] = round(100 * float(ref[r["experiment"]]["circor_val_auroc"]), 2)
            row["circor_val_reproduced"] = round(100 * float(r["physionet22_val_auroc"]), 2)
        rows.append(row)
    if not rows:
        log("No finished experiments to compare.")
        return
    dest = os.path.join(out, "comparison_with_reference.csv")
    cols = []
    for row in rows:
        cols += [c for c in row if c not in cols]
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    log(f"Compared {len(rows)} experiments with results/phase_results.csv: largest AUROC difference {worst:.2f} points ({dest}). "
        "Original weights scored in fp32 differ from the fp16 reference only in the last digits; retrained weights are expected to differ more.")


def challenge(py, source_dir):
    out = os.path.join(RUN_DIR, "challenge")
    os.makedirs(out, exist_ok=True)
    cmd = [py, PIPELINE, "--challenge_eval", "--db_path", os.path.join(DATA_DIR, DB_NAME),
           "--challenge_dir", os.path.abspath(source_dir), "--eval_out", out]
    if stream(cmd, os.path.join(out, "run.log"), ROOT) != 0:
        fail(f"Challenge comparison failed. See {out}/run.log.")
    run([py, os.path.join(ROOT, "analysis", "phase_metrics.py"), "challenge", "--out-dirs", out, "--out", out])


def demo(py):
    """Smoke run on a synthetic database (no restricted data): build it, score it with the unmodified AudioSet model, print the AUROC table."""
    db = os.path.join(DATA_DIR, "demo_phases.db")
    out = os.path.join(RUN_DIR, "demo")
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(db):
        run([py, os.path.join(ROOT, "data_build", "make_demo_db.py"), "--out", db])
    cmd = [py, PIPELINE, "--phases_eval", "--db_path", db, "--run_only", "00_dryrun_audioset_zeroshot", "--eval_smoke_patients", "3",
           "--eval_out", out, "--eval_batch_size", "4"]
    log(f"Scoring the synthetic demo database with the unmodified AudioSet model (needs internet once for the model; log: {out}/run.log)")
    rc = stream(cmd, os.path.join(out, "run.log"), ROOT)
    if rc != 0:
        fail(f"the demo run finished with exit code {rc}; see {out}/run.log")
    summary = os.path.join(out, "phases_eval_summary_smoke.csv")
    if not os.path.exists(summary):
        fail(f"the demo run produced no summary at {summary}")
    with open(summary) as fh:
        row = next(csv.DictReader(fh))
    cols = [c for c in row if c.endswith(("triage_all_auroc", "echo_all_auroc"))]
    log("Demo AUROCs (synthetic data; this checks that the pipeline runs end to end, it is not a result): "
        + ", ".join(f"{c.replace('_auroc', '')} {float(row[c]):.2f}" for c in sorted(cols) if row.get(c) not in ("", None)))


def run_tests(py):
    for t in ("test_metrics_and_augmentation.py", "test_phases.py", "test_phase_metrics_offline.py", "test_screening_metrics.py", "test_demo_db.py",
              "test_challenge_comparison.py", "test_attribution_helpers.py"):
        run([py, os.path.join(ROOT, "tests", t)], cwd=ROOT)


def has_weights(path):
    return os.path.isdir(path) and any(os.path.isfile(os.path.join(path, d, "best_model", "config.json")) for d in os.listdir(path))


def main():
    global SSL_CONTEXT
    ap = argparse.ArgumentParser(description="Reproduce the evaluation of the paper.")
    ap.add_argument("--check", action="store_true", help="environment, data and unit tests only")
    ap.add_argument("--train", action="store_true", help="train the 80 CirCor models; score the external phases when the approved database is present")
    ap.add_argument("--evaluate", action="store_true", help="score saved weights (needs --weights)")
    ap.add_argument("--challenge", action="store_true", help="retrain and evaluate both Challenge entries")
    ap.add_argument("--challenge-dir", default=os.path.join(DATA_DIR, "challenge"),
                    help="CirCor annotations and optional Challenge archives")
    ap.add_argument("--weights", default=None, help="folder with one subfolder per experiment")
    ap.add_argument("--retrained", action="store_true", help="the weights are your own retrained models")
    ap.add_argument("--report", action="store_true", help="write results_reproduced/report.md from the shipped result tables (no data or GPU needed)")
    ap.add_argument("--demo", action="store_true", help="smoke run on a synthetic database, without the restricted data (needs internet once for the AudioSet model)")
    a = ap.parse_args()
    modes = [a.check, a.train, a.evaluate, a.challenge, a.demo, a.report]
    if not any(modes):
        a.check = True
    if a.report:
        check_system(4)
        py = setup_environment()
        run([py, os.path.join(ROOT, "analysis", "make_report.py"), "--results", os.path.join(ROOT, "results"),
             "--out", os.path.join(ROOT, "results_reproduced")])
        return
    if a.demo:  # no restricted data needed: environment, unit tests, synthetic database, one scored model
        check_system(8)
        py = setup_environment()
        report_device(py)
        run_tests(py)
        demo(py)
        log("Demo finished: the environment, the tests and the data-to-AUROC path work.")
        return
    need_gpu_work = a.train or a.evaluate or a.challenge
    check_system(MIN_FREE_GB_TRAIN if a.train else 12)
    py = setup_environment()
    SSL_CONTEXT = make_ssl_context(py)
    database = fetch_data(need_noise=a.train, need_phases=a.evaluate or a.challenge)
    validate_data(py, database)
    report_device(py)
    run_tests(py)
    if a.train:
        train_all(py, database)
        if os.path.basename(database) == DB_NAME:
            evaluate(py, RUN_DIR, retrained=True)
    if a.challenge:
        challenge(py, a.challenge_dir)
    if a.evaluate:
        weights = a.weights or (RUN_DIR if has_weights(RUN_DIR) else None)
        if not weights:
            fail("--evaluate needs --weights DIR (one folder per experiment), or run --train first.")
        retrained = a.retrained or weights == RUN_DIR
        evaluate(py, weights, retrained)
    if a.check and not need_gpu_work:
        log("Check finished: environment, data and unit tests are fine.")


if __name__ == "__main__":
    main()
