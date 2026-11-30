import os
import argparse
import glob
import shutil
import json
import sqlite3
import random
import time
import sys
import subprocess

import importlib.util

REQUIRED_PACKAGES = ["mlflow", "loguru", "optuna", "zstandard", "soundfile", "librosa"]
missing = [pkg for pkg in REQUIRED_PACKAGES if importlib.util.find_spec(pkg) is None]
if missing:
    if os.environ.get("_DEPENDENCIES_INSTALLED") == "1":
        raise ImportError(f"Packages still missing after installation: {missing}")
    print(f"Installing missing packages: {' '.join(missing)}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
    os.environ["_DEPENDENCIES_INSTALLED"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import mlflow
import zstandard as zstd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torchaudio
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
)
import scipy.signal
import csv
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from datasets import Dataset
from loguru import logger
from transformers import (
    EarlyStoppingCallback,
    TrainerCallback,
    Trainer,
    TrainingArguments,
    AutoFeatureExtractor,
)

TARGET_SAMPLE_RATE = 16000
MAX_LEN_SAMPLES = 160000
DEFAULT_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"


def safe_gcs_upload(local_path, bucket_name, gcs_path, gcs_client=None):
    if gcs_client is None:
        return False
    if not os.path.exists(local_path):
        print(f"GCS: Skipping upload - file not found: {local_path}")
        return False
    try:
        from google.cloud import storage as gcs

        client = gcs_client or gcs.Client()
        client.bucket(bucket_name).blob(gcs_path).upload_from_filename(local_path)
        print(f"GCS: Uploaded {local_path} -> gs://{bucket_name}/{gcs_path}")
        return True
    except Exception as e:
        print(f"GCS: Upload failed for {local_path}: {e}")
        return False


# Losses
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.60, gamma=2.0, reduction="mean", label_smoothing=0.0):
        super().__init__()
        self.alpha, self.gamma, self.reduction, self.label_smoothing = (
            alpha,
            gamma,
            reduction,
            label_smoothing,
        )

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(
            logits, targets, reduction="none", label_smoothing=self.label_smoothing
        )
        pt = torch.exp(-ce_loss)
        alpha_t = torch.where(
            targets == 1,
            torch.tensor(self.alpha, dtype=logits.dtype, device=logits.device),
            torch.tensor(1.0 - self.alpha, dtype=logits.dtype, device=logits.device),
        )
        focal_loss = alpha_t * ((1.0 - pt) ** self.gamma) * ce_loss
        return (
            focal_loss.mean()
            if self.reduction == "mean"
            else focal_loss.sum() if self.reduction == "sum" else focal_loss
        )


def _locate_db(path):
    """Return a path to a SQLite DB that contains an ``audio_info`` table, searching ``path`` (a .db file or a directory, recursively)."""
    if not path:
        return None
    candidates = []
    if os.path.isfile(path) and path.endswith(".db"):
        candidates.append(path)
    elif os.path.isdir(path):
        for root, _dirs, files in os.walk(path, followlinks=True):
            for f in files:
                if f.endswith(".db"):
                    candidates.append(os.path.join(root, f))
    for db in candidates:
        try:
            con = sqlite3.connect(db)
            row = con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='audio_info'"
            ).fetchone()
            con.close()
            if row:
                return db
        except Exception:
            continue
    return None


# Entry point
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db_path",
        type=str,
        default=None,
        help="Path to DB. Required unless using --use_kaggle_dataset",
    )
    parser.add_argument("--ohh_folder", type=str, default=None)
    parser.add_argument(
        "--challenge_comparison",
        action="store_true",
        help="Run only the comparison with the PhysioNet Challenge 2022 entries (experiments 80-81).",
    )
    parser.add_argument("--challenge_eval", action="store_true",
                        help="Retrain the two Challenge entries on the CirCor training split and score them on the CirCor validation split, "
                        "Phase 1 and Phase 2.")
    parser.add_argument(
        "--challenge_dir",
        type=str,
        default=None,
        help="Directory with the CirCor annotations and optional Challenge archives.",
    )
    parser.add_argument(
        "--challenge_smoke",
        action="store_true",
        help="Fast plumbing check of experiments 80-81 (few patients and epochs); also CHALLENGE_SMOKE=1.",
    )
    parser.add_argument("--weights_root", type=str, nargs="+", default=None,
                        help="one or more folders, each with one subfolder per experiment (best_model/, checkpoint-*/ "
                        "or the model files). On Kaggle the attached ast-weights-* datasets are used when omitted.")
    parser.add_argument("--eval_time_budget_hours", type=float, default=0.0,
                        help="do not start a new experiment after this many hours (0 = no limit).")
    parser.add_argument("--eval_out", type=str, default=None,
                        help="Folder for evaluation outputs.")
    parser.add_argument("--eval_retrained", action="store_true",
                        help="the weights were retrained locally (reproduction), so a different SHA-256 or a "
                        "validation AUROC that differs from the original run is recorded instead of stopping the run.")
    parser.add_argument("--phases_eval", action="store_true",
                        help="Score saved weights on the CirCor validation split, Phase 1 and Phase 2 (blind); see run_phases_eval.")
    parser.add_argument("--eval_no_cache", action="store_true",
                        help="--phases_eval: do not cache the model input features (slower; the logits are identical).")
    parser.add_argument("--eval_skip_stock", action="store_true",
                        help="--phases_eval: do not score the stock AudioSet model (it is scored in one kernel only).")
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--eval_fp16", action="store_true",
                        help="score with fp16 autocast on CUDA (faster; scores differ slightly from fp32).")
    parser.add_argument("--eval_smoke_patients", type=int, default=0,
                        help="Score a small subset without verifying the published counts.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--effective_batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument(
        "--mil_strategy",
        type=str,
        default="earlyfusionkhead",
        choices=["earlyfusionkhead", "gated_attention", "latefusionkhead"],
    )
    parser.add_argument("--use_focal_loss", action="store_true")
    parser.add_argument("--focal_alpha", type=float, default=0.60)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--unfreeze_top", action="store_true")
    parser.add_argument(
        "--use_lora", action="store_true", help="Use LoRA for PEFT on AST backbone"
    )
    parser.add_argument("--experiment_name", type=str, default="default")
    parser.add_argument("--use_spec_augment", action="store_true")
    parser.add_argument("--use_random_eq", action="store_true")
    parser.add_argument("--use_lung_noise", action="store_true")
    parser.add_argument("--use_polarity_flip", action="store_true")
    parser.add_argument("--use_position_dropout", action="store_true")
    parser.add_argument("--use_freq_mixstyle", action="store_true")
    parser.add_argument("--use_gain_jitter", action="store_true")
    parser.add_argument(
        "--use_pre_emphasis",
        action="store_true",
        help="Apply pre-emphasis filtering (ignored if run_suite is used)",
    )
    parser.add_argument("--lambda_val", type=float, default=None)
    parser.add_argument("--gcs_bucket", type=str, default=None)
    parser.add_argument("--optuna_study_name", type=str, default="prod_study")
    parser.add_argument("--optuna_storage", type=str, default="sqlite:///optuna.db")
    parser.add_argument(
        "--noise_dir",
        type=str,
        default=None,
        help="Path to ICBHI noise folder. Required for noise augmentation experiments.",
    )
    parser.add_argument(
        "--run_suite", action="store_true", help="Run all experiments in the suite"
    )
    parser.add_argument(
        "--run_only",
        type=str,
        nargs="+",
        default=[],
        help="Experiment names to run (e.g. 13_prod_hpss_eq). If empty, all suite experiments run.",
    )
    parser.add_argument("--max_duration_seconds", type=float, default=10.0)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of dataloader workers. Max 4 on Kaggle T4x2 to avoid deadlocks.",
    )
    parser.add_argument(
        "--use_kaggle_dataset",
        action="store_true",
        help="Automatically download or mount the Kaggle dataset",
    )
    parser.add_argument(
        "--resume_dir",
        type=str,
        default=None,
        help="Directory to check for existing results to skip completed experiments",
    )
    parser.add_argument(
        "--skip_model_save",
        action="store_true",
        help="Do not save the trained model (metrics and logs are still written)",
    )
    parser.add_argument(
        "--test_mode",
        action="store_true",
        help="Dry run: first experiment only, 2 epochs",
    )
    args = parser.parse_args()
    if getattr(args, "challenge_eval", False):
        sys.exit(run_challenge_only(args, "/kaggle/working" if os.path.exists("/kaggle/working") else "."))
    if getattr(args, "phases_eval", False):
        sys.exit(run_phases_eval(args, "/kaggle/working" if os.path.exists("/kaggle/working") else "."))
    run_start = time.time()

    print(
        f"Unified murmur pipeline, {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        flush=True,
    )
    print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__}", flush=True)
    if torch.cuda.is_available():
        print(
            f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB",
            flush=True,
        )
    elif torch.backends.mps.is_available():
        print("Device: Apple MPS", flush=True)
    else:
        print("Device: CPU (no GPU detected)", flush=True)
    print(f"Args: {vars(args)}", flush=True)

    AIP_MODEL_DIR = os.environ.get("AIP_MODEL_DIR", None)
    is_vertex = AIP_MODEL_DIR is not None

    if is_vertex:
        print("Vertex AI detected. Using local /tmp/results for intermediate files.")
        output_dir = "/tmp/results"
    elif os.path.exists("/kaggle/working"):
        print("Kaggle: Detected /kaggle/working directory. Using it as output_dir.")
        output_dir = "/kaggle/working"
    else:
        output_dir = "."
    os.makedirs(output_dir, exist_ok=True)
    resume_dir = args.resume_dir if args.resume_dir else output_dir

    if args.use_kaggle_dataset:
        print(
            "Kaggle: --use_kaggle_dataset specified. Attempting to locate or download dataset...",
            flush=True,
        )
        dataset_path = None

        candidates = [
            "/kaggle/input/mumurdetection",
            "/kaggle/input/someshbsaini/mumurdetection",
        ]

        if os.path.exists("/kaggle/input"):
            _found_db = _locate_db("/kaggle/input")
            if _found_db:
                candidates.insert(0, os.path.dirname(_found_db))

        for cand in candidates:
            if os.path.exists(cand):
                print(f"Kaggle: Native Kaggle mount found at {cand}", flush=True)
                dataset_path = cand
                break

        if not dataset_path:
            try:
                import kagglehub

                print(
                    "Kaggle: Downloading someshbsaini/mumurdetection via kagglehub...",
                    flush=True,
                )
                dataset_path = kagglehub.dataset_download("someshbsaini/mumurdetection")
                print(f"Kaggle: Dataset downloaded to {dataset_path}", flush=True)
            except Exception as e:
                print(f"Kaggle: kagglehub download failed: {e}")
                print(
                    "\nIf you are running this in a non-interactive (background/Save Version) Kaggle session, "
                    "dynamic downloads are blocked by Kaggle. You must manually attach the dataset 'someshbsaini/mumurdetection' "
                    "in the Kaggle Notebook settings (Add Input -> search for 'someshbsaini/mumurdetection').",
                    flush=True,
                )
                sys.exit(1)

        if dataset_path:
            db_cand = _locate_db(dataset_path)
            if db_cand:
                args.db_path = db_cand
                print(f"Kaggle: Auto-assigned db_path: {args.db_path}", flush=True)

            ohh_cand_1 = os.path.join(
                dataset_path, "ohh_2025_dataset", "onehearthealth_2025_per_patient"
            )
            ohh_cand_2 = os.path.join(dataset_path, "onehearthealth_2025_per_patient")
            ohh_zip_cand = os.path.join(dataset_path, "ohh_2025_dataset.zip")
            if os.path.exists(ohh_cand_1):
                args.ohh_folder = ohh_cand_1
            elif os.path.exists(ohh_cand_2):
                args.ohh_folder = ohh_cand_2
            elif os.path.exists(ohh_zip_cand):
                import zipfile

                print(
                    f"Kaggle: Found zipped OHH dataset at {ohh_zip_cand}. Extracting to /tmp/ohh_unzipped...",
                    flush=True,
                )
                with zipfile.ZipFile(ohh_zip_cand, "r") as zip_ref:
                    zip_ref.extractall("/tmp/ohh_unzipped")

                extracted_root = "/tmp/ohh_unzipped"
                for sub in os.listdir(extracted_root):
                    cand = os.path.join(extracted_root, sub)
                    if os.path.isdir(cand) and os.path.isdir(
                        os.path.join(cand, "Abnormal")
                    ):
                        extracted_root = cand
                        break
                args.ohh_folder = extracted_root
                print(
                    f"Kaggle: Extracted OHH dataset ready at {args.ohh_folder}",
                    flush=True,
                )

            if args.ohh_folder:
                print(
                    f"Kaggle: Auto-assigned ohh_folder: {args.ohh_folder}", flush=True
                )

            noise_cand_1 = os.path.join(dataset_path, "ICBHI_noise")
            noise_cand_2 = os.path.join(dataset_path, "noise")
            noise_cand_3 = os.path.join(dataset_path, "ICBHI2017")
            noise_cand_3_nested = os.path.join(dataset_path, "ICBHI2017", "ICBHI2017")
            noise_cand_4 = "/kaggle/input/icbhi-noise-dataset/ICBHI2017"
            noise_cand_5 = "/kaggle/input/icbhi-noise-dataset"
            noise_zip_cand = os.path.join(dataset_path, "ICBHI2017.zip")

            if os.path.exists(noise_cand_1):
                args.noise_dir = noise_cand_1
                print(f"Kaggle: Auto-assigned noise_dir: {args.noise_dir}", flush=True)
            elif os.path.exists(noise_cand_2):
                args.noise_dir = noise_cand_2
                print(f"Kaggle: Auto-assigned noise_dir: {args.noise_dir}", flush=True)
            elif os.path.exists(noise_cand_3_nested):
                args.noise_dir = noise_cand_3_nested
                print(
                    f"Kaggle: Auto-assigned noise_dir: {args.noise_dir} (Nested)",
                    flush=True,
                )
            elif os.path.exists(noise_cand_3):
                args.noise_dir = noise_cand_3
                print(f"Kaggle: Auto-assigned noise_dir: {args.noise_dir}", flush=True)
            elif os.path.exists(noise_cand_4):
                args.noise_dir = noise_cand_4
                print(f"Kaggle: Auto-assigned noise_dir: {args.noise_dir}", flush=True)
            elif os.path.exists(noise_cand_5):
                args.noise_dir = noise_cand_5
                print(f"Kaggle: Auto-assigned noise_dir: {args.noise_dir}", flush=True)
            elif os.path.exists(noise_zip_cand):
                import zipfile

                print(
                    f"Kaggle: Found zipped ICBHI dataset at {noise_zip_cand}. Extracting to /tmp/icbhi_unzipped...",
                    flush=True,
                )
                with zipfile.ZipFile(noise_zip_cand, "r") as zip_ref:
                    zip_ref.extractall("/tmp/icbhi_unzipped")

                extracted_root = "/tmp/icbhi_unzipped"
                for sub in os.listdir(extracted_root):
                    cand = os.path.join(extracted_root, sub)
                    if os.path.isdir(cand) and any(
                        f.endswith(".wav") for f in os.listdir(cand)
                    ):
                        extracted_root = cand
                        break
                args.noise_dir = extracted_root
                print(
                    f"Kaggle: Extracted ICBHI dataset ready at {args.noise_dir}",
                    flush=True,
                )
            else:
                print(
                    "Kaggle: Noise folder not found in mounted dataset. Downloading directly from public GCS bucket...",
                    flush=True,
                )
                import subprocess

                subprocess.run(
                    [
                        "gsutil",
                        "-m",
                        "cp",
                        "-r",
                        "gs://heart-quality-training-78e/data/ICBHI2017",
                        "/tmp/ICBHI_noise",
                    ]
                )
                args.noise_dir = "/tmp/ICBHI_noise/ICBHI2017"
                print(
                    f"Kaggle: Auto-assigned downloaded noise_dir: {args.noise_dir}",
                    flush=True,
                )

    if args.db_path is None:
        print(
            "ERROR: --db_path is required if --use_kaggle_dataset is not used or auto-detection failed."
        )
        sys.exit(1)

    gcs_client = None
    if args.gcs_bucket:
        try:
            from google.cloud import storage as gcs

            gcs_client = gcs.Client()
            print(
                f"GCS: Syncing previous results from gs://{args.gcs_bucket}/results/ to {resume_dir} ...",
                flush=True,
            )
            bucket = gcs_client.bucket(args.gcs_bucket)
            blobs = bucket.list_blobs(prefix="results/results_")
            for blob in blobs:
                local_path = os.path.join(resume_dir, os.path.basename(blob.name))
                if not os.path.exists(local_path):
                    blob.download_to_filename(local_path)
                    print(f"GCS: Downloaded {blob.name}", flush=True)
            global_blob = bucket.blob("results/global_results.json")
            if global_blob.exists():
                global_local = os.path.join(resume_dir, "global_results.json")
                if not os.path.exists(global_local):
                    global_blob.download_to_filename(global_local)
                    print("GCS: Downloaded global_results.json", flush=True)
        except Exception as e:
            print(
                f"GCS: Client init or sync failed: {e}. GCS uploads/sync will be skipped."
            )

    if args.gcs_bucket:
        if not os.path.exists(args.db_path):
            try:
                if gcs_client is None:
                    from google.cloud import storage as gcs

                    gcs_client = gcs.Client()
                print(
                    f"Database {args.db_path} not found locally. Searching gs://{args.gcs_bucket}/{args.db_path}..."
                )
                local_db = "/tmp/data.db"
                gcs_client.bucket(args.gcs_bucket).blob(
                    args.db_path
                ).download_to_filename(local_db)
                args.db_path = local_db
                print(f"Successfully downloaded DB to {local_db}")
            except Exception as e:
                print(
                    f"GCS: Database download failed: {e}"
                )
        else:
            print(f"Database {args.db_path} found locally. Skipping download.")

    if os.path.isdir(args.db_path):
        args.db_path = _locate_db(args.db_path) or args.db_path
    if not os.path.isfile(args.db_path):
        print(f"ERROR: database not found: {args.db_path}", flush=True)
        sys.exit(1)


    if args.ohh_folder and args.gcs_bucket:
        if not os.path.exists(args.ohh_folder):
            zip_name = "ohh_2025_dataset.zip"
            print(
                f"OHH folder {args.ohh_folder} not found. Searching for {zip_name} in GCS..."
            )
            try:
                from google.cloud import storage as gcs
                import zipfile

                client = gcs.Client()
                local_zip = "/tmp/ohh_data.zip"
                client.bucket(args.gcs_bucket).blob(zip_name).download_to_filename(
                    local_zip
                )
                print(f"Unzipping {zip_name} to /tmp/ohh_unzipped...")
                with zipfile.ZipFile(local_zip, "r") as zip_ref:
                    zip_ref.extractall("/tmp/ohh_unzipped")
                args.ohh_folder = "/tmp/ohh_unzipped"
                for sub in os.listdir(args.ohh_folder):
                    candidate = os.path.join(args.ohh_folder, sub)
                    if os.path.isdir(candidate) and os.path.isdir(
                        os.path.join(candidate, "Abnormal")
                    ):
                        print(f"Detected inner OHH folder: {candidate}")
                        args.ohh_folder = candidate
                        break
                print(f"OHH Dataset ready at {args.ohh_folder}")
            except Exception as e:
                print(
                    f"GCS: OHH Dataset setup failed: {e}. OHH cohort will be skipped."
                )
    elif not args.ohh_folder:
        print("--ohh_folder not set; OHH-2025 is read from the database.")

    noise_rng = random.Random(43)
    if args.noise_dir and os.path.exists(args.noise_dir):
        noise_files = sorted(
            [
                os.path.join(args.noise_dir, f)
                for f in os.listdir(args.noise_dir)
                if f.endswith(".wav")
            ]
        )
    else:
        noise_files = []
        if args.run_suite:
            print(
                "Warning: --noise_dir not set or not found; noise augmentation is disabled."
            )
    noise_rng.shuffle(noise_files)
    n_n = len(noise_files)
    noise_splits = {
        "train": noise_files[: int(n_n * 0.8)],
        "test": noise_files[int(n_n * 0.8) :],
    }

    patient_rng = random.Random(42)
    with sqlite3.connect(args.db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT patient_id, MAX(has_murmur) FROM audio_info WHERE project_name = 'physionet22' COLLATE NOCASE GROUP BY patient_id"
        )
        all_p = [(r[0], r[1], "physionet22") for r in cursor.fetchall()]
    murmur_p = [p for p in all_p if p[1] == 1]
    normal_p = [p for p in all_p if p[1] == 0]
    patient_rng.shuffle(murmur_p)
    patient_rng.shuffle(normal_p)
    m_split = int(len(murmur_p) * 0.8)
    n_split = int(len(normal_p) * 0.8)
    train_p = murmur_p[:m_split] + normal_p[:n_split]
    val_p = murmur_p[m_split:] + normal_p[n_split:]
    patient_rng.shuffle(train_p)
    patient_rng.shuffle(val_p)

    train_ids = {p[0] for p in train_p}
    val_ids = {p[0] for p in val_p}
    overlap = train_ids.intersection(val_ids)
    assert len(overlap) == 0, f"DATA LEAKAGE DETECTED: {len(overlap)} patients overlap."
    train_pos = sum(1 for p in train_p if p[1] == 1)
    val_pos = sum(1 for p in val_p if p[1] == 1)
    integrity_status = f"Verified: {len(train_ids)} train ({train_pos} pos, {len(train_ids)-train_pos} neg), {len(val_ids)} val ({val_pos} pos, {len(val_ids)-val_pos} neg), 0 overlap."
    print(integrity_status)

    if getattr(args, "test_mode", False):
        args.epochs = 2

    HA = 0.6
    HG = 2.0

    experiments = []
    if args.run_suite:
        experiments = [
            # Zero-shot baselines
            {
                "name": "00_dryrun_audioset_zeroshot",
                "zero_shot_pretrained": True,
                "prod_processing": False,
                "mil": "N/A",
                "cfg": {},
            },
            {
                "name": "00b_dryrun_audioset_zeroshot_stdpreproc",
                "zero_shot_pretrained": True,
                "prod_processing": False,
                "mil": "N/A",
                "cfg": {"use_standard_preprocessing": True},
            },
            # Backbone training
            {"name": "01_prod_processing_trainer_frozen",     "prod_processing": True, "mil": "N/A", "focal": False, "fa": 0.6, "fg": 2.0, "cfg": {}, "unfreeze": False},
            {"name": "02_prod_processing_trainer_unfrozen",   "prod_processing": True, "mil": "N/A", "focal": False, "fa": 0.6, "fg": 2.0, "cfg": {}, "unfreeze": True},
            {"name": "03_prod_processing_trainer_progressive", "prod_processing": True, "mil": "N/A", "focal": False, "fa": 0.6, "fg": 2.0, "cfg": {}, "unfreeze": False, "progressive_unfreeze": True},
            # Single components
            {
                "name": "04_prod_focal_loss",
                "prod_processing": True,
                "mil": "N/A",
                "focal": True,
                "fa": HA,
                "fg": HG,
                "cfg": {},
                "unfreeze": True,
            },
            {
                "name": "05_prod_spec_augment",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_spec_augment": True},
                "unfreeze": True,
            },
            {
                "name": "06_prod_noise_025",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_lung_noise": True, "lambda_val": 0.25},
                "unfreeze": True,
            },
            {
                "name": "07_prod_noise_100",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_lung_noise": True, "lambda_val": 1.0},
                "unfreeze": True,
            },
            {
                "name": "08_prod_noise_500",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_lung_noise": True, "lambda_val": 5.0},
                "unfreeze": True,
            },
            {
                "name": "09_prod_noise_mixed",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_lung_noise": True, "lambda_val": None},
                "unfreeze": True,
            },
            {
                "name": "10_prod_polarity_flip",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_polarity_flip": True},
                "unfreeze": True,
            },
            {
                "name": "11_prod_gain_jitter",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_gain_jitter": True},
                "unfreeze": True,
            },
            {"name": "11b_prod_gain_jitter_mild",    "prod_processing": True, "mil": "N/A", "focal": False, "fa": 0.6, "fg": 2.0, "cfg": {"use_gain_jitter": True, "gain_jitter_range": 0.15}, "unfreeze": True},
            {"name": "11c_prod_gain_jitter_extreme", "prod_processing": True, "mil": "N/A", "focal": False, "fa": 0.6, "fg": 2.0, "cfg": {"use_gain_jitter": True, "gain_jitter_range": 0.5}, "unfreeze": True},
            {
                "name": "12_prod_mixup",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_mixup": True},
                "unfreeze": True,
            },
            {
                "name": "13_prod_hpss_eq",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_hpss_eq": True},
                "unfreeze": True,
            },
            {
                "name": "14_prod_cardiac_crop",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_cardiac_crop": True},
                "unfreeze": True,
            },
            {
                "name": "15_prod_resp_am",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_resp_am": True},
                "unfreeze": True,
            },
            {
                "name": "16_prod_quality_weight",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_quality_weight": True},
                "unfreeze": True,
            },
            {
                "name": "17_prod_spec_moderate",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_spec_augment": True,
                    "spec_freq_mask": 24,
                    "spec_time_mask": 80,
                },
                "unfreeze": True,
            },
            {
                "name": "18_prod_spec_aggressive",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_spec_augment": True,
                    "spec_freq_mask": 40,
                    "spec_time_mask": 100,
                },
                "unfreeze": True,
            },
            {
                "name": "19_prod_spec_extreme",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_spec_augment": True,
                    "spec_freq_mask": 48,
                    "spec_time_mask": 150,
                },
                "unfreeze": True,
            },
            {
                "name": "20_prod_cspec_light",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 8,
                    "spec_time_mask": 48,
                },
                "unfreeze": True,
            },
            {
                "name": "21_prod_cspec_moderate",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 15,
                    "spec_time_mask": 80,
                },
                "unfreeze": True,
            },
            {
                "name": "22_prod_cspec_aggressive",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 24,
                    "spec_time_mask": 100,
                },
                "unfreeze": True,
            },
            {
                "name": "23_prod_cspec_ultra_light",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 5,
                    "spec_time_mask": 48,
                },
                "unfreeze": True,
            },
            # Two-component combinations
            {"name": "24_prod_spec_noisemixed",   "prod_processing": True, "mil": "N/A", "focal": False, "fa": 0.6, "fg": 2.0, "cfg": {"use_spec_augment": True, "use_lung_noise": True, "lambda_val": None}, "unfreeze": True},
            {"name": "25_prod_spec_noise025",    "prod_processing": True, "mil": "N/A", "focal": False, "fa": 0.6, "fg": 2.0, "cfg": {"use_spec_augment": True, "use_lung_noise": True, "lambda_val": 0.25}, "unfreeze": True},
            {"name": "26_prod_spec_noise100",    "prod_processing": True, "mil": "N/A", "focal": False, "fa": 0.6, "fg": 2.0, "cfg": {"use_spec_augment": True, "use_lung_noise": True, "lambda_val": 1.0}, "unfreeze": True},
            {"name": "27_prod_spec_noise500",    "prod_processing": True, "mil": "N/A", "focal": False, "fa": 0.6, "fg": 2.0, "cfg": {"use_spec_augment": True, "use_lung_noise": True, "lambda_val": 5.0}, "unfreeze": True},
            {"name": "28_prod_spec_focal",        "prod_processing": True, "mil": "N/A", "focal": True,  "fa": HA,  "fg": HG, "cfg": {"use_spec_augment": True}, "unfreeze": True},
            {"name": "29_prod_noisemixed_focal",  "prod_processing": True, "mil": "N/A", "focal": True,  "fa": HA,  "fg": HG, "cfg": {"use_lung_noise": True, "lambda_val": None}, "unfreeze": True},
            {"name": "30_prod_noise025_focal",   "prod_processing": True, "mil": "N/A", "focal": True,  "fa": HA,  "fg": HG, "cfg": {"use_lung_noise": True, "lambda_val": 0.25}, "unfreeze": True},
            {"name": "31_prod_noise100_focal",   "prod_processing": True, "mil": "N/A", "focal": True,  "fa": HA,  "fg": HG, "cfg": {"use_lung_noise": True, "lambda_val": 1.0}, "unfreeze": True},
            {"name": "32_prod_noise500_focal",   "prod_processing": True, "mil": "N/A", "focal": True,  "fa": HA,  "fg": HG, "cfg": {"use_lung_noise": True, "lambda_val": 5.0}, "unfreeze": True},
            {
                "name": "33_prod_hpss_noisemixed",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": HA,
                "fg": HG,
                "cfg": {
                    "use_hpss_eq": True,
                    "use_lung_noise": True,
                    "lambda_val": None,
                },
                "unfreeze": True,
            },
            {
                "name": "34_prod_hpss_noise025",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": HA,
                "fg": HG,
                "cfg": {
                    "use_hpss_eq": True,
                    "use_lung_noise": True,
                    "lambda_val": 0.25,
                },
                "unfreeze": True,
            },
            {
                "name": "35_prod_hpss_noise100",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": HA,
                "fg": HG,
                "cfg": {"use_hpss_eq": True, "use_lung_noise": True, "lambda_val": 1.0},
                "unfreeze": True,
            },
            {
                "name": "36_prod_hpss_noise500",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": HA,
                "fg": HG,
                "cfg": {"use_hpss_eq": True, "use_lung_noise": True, "lambda_val": 5.0},
                "unfreeze": True,
            },
            {
                "name": "37_prod_hpss_spec",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": HA,
                "fg": HG,
                "cfg": {"use_hpss_eq": True, "use_spec_augment": True},
                "unfreeze": True,
            },
            {
                "name": "38_prod_hpss_cspec_ultra_light",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": HA,
                "fg": HG,
                "cfg": {
                    "use_hpss_eq": True,
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 5,
                    "spec_time_mask": 48,
                },
                "unfreeze": True,
            },
            {
                "name": "39_prod_hpss_focal",
                "prod_processing": True,
                "mil": "N/A",
                "focal": True,
                "fa": HA,
                "fg": HG,
                "cfg": {"use_hpss_eq": True},
                "unfreeze": True,
            },
            {
                "name": "40_prod_cspec_ultra_light_noisemixed",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": HA,
                "fg": HG,
                "cfg": {
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 5,
                    "spec_time_mask": 48,
                    "use_lung_noise": True,
                    "lambda_val": None,
                },
                "unfreeze": True,
            },
            {
                "name": "41_prod_cspec_ultra_light_noise025",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": HA,
                "fg": HG,
                "cfg": {
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 5,
                    "spec_time_mask": 48,
                    "use_lung_noise": True,
                    "lambda_val": 0.25,
                },
                "unfreeze": True,
            },
            {
                "name": "42_prod_cspec_ultra_light_noise100",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": HA,
                "fg": HG,
                "cfg": {
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 5,
                    "spec_time_mask": 48,
                    "use_lung_noise": True,
                    "lambda_val": 1.0,
                },
                "unfreeze": True,
            },
            {
                "name": "43_prod_cspec_ultra_light_noise500",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": HA,
                "fg": HG,
                "cfg": {
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 5,
                    "spec_time_mask": 48,
                    "use_lung_noise": True,
                    "lambda_val": 5.0,
                },
                "unfreeze": True,
            },
            {
                "name": "44_prod_cspec_ultra_light_focal",
                "prod_processing": True,
                "mil": "N/A",
                "focal": True,
                "fa": HA,
                "fg": HG,
                "cfg": {
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 5,
                    "spec_time_mask": 48,
                },
                "unfreeze": True,
            },
            {
                "name": "45_prod_gain_jitter_noisemixed",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_gain_jitter": True,
                    "use_lung_noise": True,
                    "lambda_val": None,
                },
                "unfreeze": True,
            },
            {
                "name": "46_prod_gain_jitter_noise025",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_gain_jitter": True,
                    "use_lung_noise": True,
                    "lambda_val": 0.25,
                },
                "unfreeze": True,
            },
            {
                "name": "47_prod_gain_jitter_noise100",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_gain_jitter": True,
                    "use_lung_noise": True,
                    "lambda_val": 1.0,
                },
                "unfreeze": True,
            },
            {
                "name": "48_prod_gain_jitter_noise500",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_gain_jitter": True,
                    "use_lung_noise": True,
                    "lambda_val": 5.0,
                },
                "unfreeze": True,
            },
            {
                "name": "49_prod_gain_jitter_focal",
                "prod_processing": True,
                "mil": "N/A",
                "focal": True,
                "fa": HA,
                "fg": HG,
                "cfg": {"use_gain_jitter": True},
                "unfreeze": True,
            },
            {
                "name": "50_prod_gain_jitter_hpss",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_gain_jitter": True, "use_hpss_eq": True},
                "unfreeze": True,
            },
            {
                "name": "51_prod_gain_jitter_cardiac_crop",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_gain_jitter": True, "use_cardiac_crop": True},
                "unfreeze": True,
            },
            {
                "name": "52_prod_gain_jitter_spec",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_gain_jitter": True, "use_spec_augment": True},
                "unfreeze": True,
            },
            {
                "name": "53_prod_gain_jitter_cspec_ultra_light",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_gain_jitter": True,
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 5,
                    "spec_time_mask": 48,
                },
                "unfreeze": True,
            },
            {
                "name": "54_prod_gain_jitter_quality_weight",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_gain_jitter": True, "use_quality_weight": True},
                "unfreeze": True,
            },
            {
                "name": "55_prod_cardiac_crop_noisemixed",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_cardiac_crop": True,
                    "use_lung_noise": True,
                    "lambda_val": None,
                },
                "unfreeze": True,
            },
            {
                "name": "56_prod_cardiac_crop_noise025",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_cardiac_crop": True,
                    "use_lung_noise": True,
                    "lambda_val": 0.25,
                },
                "unfreeze": True,
            },
            {
                "name": "57_prod_cardiac_crop_noise100",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_cardiac_crop": True,
                    "use_lung_noise": True,
                    "lambda_val": 1.0,
                },
                "unfreeze": True,
            },
            {
                "name": "58_prod_cardiac_crop_noise500",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_cardiac_crop": True,
                    "use_lung_noise": True,
                    "lambda_val": 5.0,
                },
                "unfreeze": True,
            },
            {
                "name": "59_prod_cardiac_crop_focal",
                "prod_processing": True,
                "mil": "N/A",
                "focal": True,
                "fa": HA,
                "fg": HG,
                "cfg": {"use_cardiac_crop": True},
                "unfreeze": True,
            },
            {
                "name": "60_prod_cardiac_crop_hpss",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_cardiac_crop": True, "use_hpss_eq": True},
                "unfreeze": True,
            },
            {
                "name": "61_prod_cardiac_crop_spec",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_cardiac_crop": True, "use_spec_augment": True},
                "unfreeze": True,
            },
            {
                "name": "62_prod_cardiac_crop_cspec_ultra_light",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_cardiac_crop": True,
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 5,
                    "spec_time_mask": 48,
                },
                "unfreeze": True,
            },
            {
                "name": "63_prod_cardiac_crop_quality_weight",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_cardiac_crop": True, "use_quality_weight": True},
                "unfreeze": True,
            },
            {
                "name": "64_prod_quality_weight_noisemixed",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_quality_weight": True,
                    "use_lung_noise": True,
                    "lambda_val": None,
                },
                "unfreeze": True,
            },
            {
                "name": "65_prod_quality_weight_noise025",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_quality_weight": True,
                    "use_lung_noise": True,
                    "lambda_val": 0.25,
                },
                "unfreeze": True,
            },
            {
                "name": "66_prod_quality_weight_noise100",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_quality_weight": True,
                    "use_lung_noise": True,
                    "lambda_val": 1.0,
                },
                "unfreeze": True,
            },
            {
                "name": "67_prod_quality_weight_noise500",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_quality_weight": True,
                    "use_lung_noise": True,
                    "lambda_val": 5.0,
                },
                "unfreeze": True,
            },
            {
                "name": "68_prod_quality_weight_focal",
                "prod_processing": True,
                "mil": "N/A",
                "focal": True,
                "fa": HA,
                "fg": HG,
                "cfg": {"use_quality_weight": True},
                "unfreeze": True,
            },
            {
                "name": "69_prod_quality_weight_hpss",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_quality_weight": True, "use_hpss_eq": True},
                "unfreeze": True,
            },
            {
                "name": "70_prod_quality_weight_spec",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {"use_quality_weight": True, "use_spec_augment": True},
                "unfreeze": True,
            },
            {
                "name": "71_prod_quality_weight_cspec_ultra_light",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_quality_weight": True,
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 5,
                    "spec_time_mask": 48,
                },
                "unfreeze": True,
            },
            # Three-component combinations
            {
                "name": "72_prod_hpss_noisemixed_focal",
                "prod_processing": True,
                "mil": "N/A",
                "focal": True,
                "fa": HA,
                "fg": HG,
                "cfg": {"use_hpss_eq": True, "use_lung_noise": True, "lambda_val": None},
                "unfreeze": True,
            },
            {
                "name": "73_prod_hpss_noise025_focal",
                "prod_processing": True,
                "mil": "N/A",
                "focal": True,
                "fa": HA,
                "fg": HG,
                "cfg": {"use_hpss_eq": True, "use_lung_noise": True, "lambda_val": 0.25},
                "unfreeze": True,
            },
            {
                "name": "74_prod_gain_jitter_cspec_ultra_light_noise100",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_gain_jitter": True,
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 5,
                    "spec_time_mask": 48,
                    "use_lung_noise": True,
                    "lambda_val": 1.0,
                },
                "unfreeze": True,
            },
            {
                "name": "75_prod_gain_jitter_cspec_ultra_light_noise025",
                "prod_processing": True,
                "mil": "N/A",
                "focal": False,
                "fa": 0.6,
                "fg": 2.0,
                "cfg": {
                    "use_gain_jitter": True,
                    "use_spec_augment": True,
                    "spec_cardiac_constrained": True,
                    "spec_freq_mask": 5,
                    "spec_time_mask": 48,
                    "use_lung_noise": True,
                    "lambda_val": 0.25,
                },
                "unfreeze": True,
            },
            {
                "name": "76_prod_hpss_noise100_focal",
                "prod_processing": True,
                "mil": "N/A",
                "focal": True,
                "fa": HA,
                "fg": HG,
                "cfg": {"use_hpss_eq": True, "use_lung_noise": True, "lambda_val": 1.0},
                "unfreeze": True,
            },
            {
                "name": "77_prod_cardiac_crop_noisemixed_focal",
                "prod_processing": True,
                "mil": "N/A",
                "focal": True,
                "fa": HA,
                "fg": HG,
                "cfg": {
                    "use_cardiac_crop": True,
                    "use_lung_noise": True,
                    "lambda_val": None,
                },
                "unfreeze": True,
            },
            {
                "name": "78_prod_gain_jitter_hpss_focal",
                "prod_processing": True,
                "mil": "N/A",
                "focal": True,
                "fa": HA,
                "fg": HG,
                "cfg": {"use_gain_jitter": True, "use_hpss_eq": True},
                "unfreeze": True,
            },
        ]
    else:
        experiments = [
            {
                "name": args.experiment_name,
                "mil": args.mil_strategy,
                "focal": args.use_focal_loss,
                "fa": args.focal_alpha,
                "fg": args.focal_gamma,
                "cfg": {
                    "use_spec_augment": args.use_spec_augment,
                    "spec_freq_mask": getattr(args, "spec_freq_mask", 12),
                    "spec_time_mask": getattr(args, "spec_time_mask", 48),
                    "spec_cardiac_constrained": getattr(
                        args, "spec_cardiac_constrained", False
                    ),
                    "use_random_eq": args.use_random_eq,
                    "use_lung_noise": args.use_lung_noise,
                    "lambda_val": args.lambda_val,
                    "use_pre_emphasis": getattr(args, "use_pre_emphasis", False),
                    "use_polarity_flip": args.use_polarity_flip,
                    "use_position_dropout": args.use_position_dropout,
                    "use_freq_mixstyle": getattr(args, "use_freq_mixstyle", False),
                    "use_gain_jitter": getattr(args, "use_gain_jitter", False),
                    "use_hpss_eq": getattr(args, "use_hpss_eq", False),
                    "use_mixup": getattr(args, "use_mixup", False),
                    "mixup_alpha": getattr(args, "mixup_alpha", 0.4),
                },
                "unfreeze": args.unfreeze_top,
            }
        ]
    if getattr(args, "challenge_comparison", False):
        experiments = [
            {"name": "81_cmp_heartech", "challenge_entry": "HearTech"},
            {"name": "80_cmp_cued_acoustics", "challenge_entry": "CUEDAcoustics"},
        ]

    global_results = {}

    resume_global_path = os.path.join(resume_dir, "global_results.json")
    if os.path.exists(resume_global_path):
        try:
            with open(resume_global_path, "r") as f:
                prev_global = json.load(f)
                global_results.update(prev_global)
                print(
                    f"Resume: Loaded {len(prev_global)} previous experiments from {resume_global_path}",
                    flush=True,
                )
        except Exception as e:
            print(
                f"Resume warning: failed to parse previous global_results.json: {e}",
                flush=True,
            )

    if getattr(args, "run_only", None):
        unknown = sorted(set(args.run_only) - {e["name"] for e in experiments})
        if unknown:
            print(f"ERROR: unknown experiment name(s): {', '.join(unknown)}", flush=True)
            sys.exit(1)
        experiments = [e for e in experiments if e["name"] in args.run_only]

    if any(e.get("cfg", {}).get("use_lung_noise") for e in experiments) and not noise_splits["train"]:
        print("ERROR: the selected experiments add respiratory noise, but no .wav files were found "
              "in --noise_dir.", flush=True)
        sys.exit(1)

    if getattr(args, "test_mode", False):
        experiments = experiments[:1]
        print(
            f"Test mode: running only {experiments[0]['name']} for 2 epochs",
            flush=True,
        )

    executed_count = 0
    for exp_idx, exp in enumerate(experiments):
        elapsed_time = time.time() - run_start
        if os.path.exists("/kaggle/working") and elapsed_time > (10 * 3600):
            print(
                "\n10 hours elapsed. Exiting so that Kaggle saves the outputs.",
                flush=True,
            )
            break

        if getattr(args, "run_only", None) and exp["name"] not in args.run_only:
            continue
        print(
            f"\nExperiment {exp_idx+1}/{len(experiments)}: {exp['name']}",
            flush=True,
        )

        resume_file = os.path.join(resume_dir, f"results_{exp['name']}.json")
        if os.path.exists(resume_file):
            try:
                with open(resume_file, "r") as f:
                    prev_results = json.load(f)
                if prev_results.get("status") == "SUCCESS":
                    print(
                        f"Resume: Skipping {exp['name']} - found successful completion in {resume_file}.",
                        flush=True,
                    )
                    global_results[exp["name"]] = prev_results
                    continue
            except Exception as e:
                print(
                    f"Resume warning: Could not read {resume_file}. Re-running experiment. Error: {e}",
                    flush=True,
                )

        if exp.get("challenge_entry"):
            exp_start = time.time()
            try:
                results = run_challenge_entry_experiment(args, exp, output_dir)
                results["status"] = "SUCCESS"
                results["name"] = exp["name"]
            except Exception as e:
                import traceback

                traceback.print_exc()
                print(f"\nExperiment {exp['name']} failed: {e}", flush=True)
                results = {"name": exp["name"], "status": "FAILED", "error": str(e)}
            results["wall_time_seconds"] = round(time.time() - exp_start, 1)
            global_results[exp["name"]] = results
            executed_count += 1
            print(f"Finished {exp['name']}: status {results['status']}, wall time {results['wall_time_seconds']:.0f} s",
                  flush=True)
            with open(os.path.join(output_dir, f"results_{exp['name']}.json"), "w") as f:
                json.dump(results, f, indent=2)
            continue

        if exp.get("zero_shot_pretrained", False):
            import logging

            logging.info(f"Running zero-shot dry-run experiment: {exp['name']}")
            exp_start = time.time()
            try:
                results = run_zero_shot_audioset_baseline(args, exp, output_dir)
                results["status"] = "SUCCESS"
                results["name"] = exp["name"]
            except Exception as e:
                print(
                    f"\nZero-shot experiment {exp['name']} failed: {e}",
                    flush=True,
                )
                results = {"name": exp["name"], "status": "FAILED", "error": str(e)}

            results["split_integrity"] = "N/A (no training/eval split - zero-shot)"
            results["wall_time_seconds"] = round(time.time() - exp_start, 1)
            global_results[exp["name"]] = results
            executed_count += 1
            print(
                f"Finished {exp['name']}: status {results['status']}, calibration score {results.get('best_cal_score', 0):.4f}, wall time {results['wall_time_seconds']:.0f} s",
                flush=True,
            )

            result_path = os.path.join(output_dir, f"results_{exp['name']}.json")
            with open(result_path, "w") as f:
                json.dump(results, f, indent=2)
            continue

        if exp.get("prod_processing", False):
            import logging

            logging.info(f"Running PROD processing experiment: {exp['name']}")
            exp_start = time.time()
            try:
                results = run_prod_pipeline_experiment(
                    args, exp, resume_dir, noise_splits, output_dir
                )
                results["status"] = "SUCCESS"
                results["name"] = exp["name"]
            except Exception as e:
                print(
                    f"\nExperiment {exp['name']} failed: {e}",
                    flush=True,
                )
                results = {"name": exp["name"], "status": "FAILED", "error": str(e)}

            results["split_integrity"] = "Verified inside PROD Pipeline"
            results["wall_time_seconds"] = round(time.time() - exp_start, 1)
            global_results[exp["name"]] = results
            executed_count += 1
            print(
                f"Finished {exp['name']}: status {results['status']}, calibration score {results.get('best_cal_score', 0):.4f}, wall time {results['wall_time_seconds']:.0f} s",
                flush=True,
            )

            result_path = os.path.join(output_dir, f"results_{exp['name']}.json")
            with open(result_path, "w") as f:
                json.dump(results, f, indent=2)
            continue

        print(
            f"Skipping {exp['name']}: the non-PROD (MIL) experiment path was removed.",
            flush=True,
        )
        global_results[exp["name"]] = {
            "name": exp["name"],
            "status": "SKIPPED",
            "reason": "MIL path removed",
        }
        executed_count += 1

    global_path = os.path.join(output_dir, "global_results.json")
    with open(global_path, "w") as f:
        json.dump(global_results, f, indent=2)

    if os.path.exists("/content/drive/MyDrive"):
        try:
            drive_results_dir = "/content/drive/MyDrive/OHH_Murmur_Results"
            shutil.copy(global_path, drive_results_dir)
            print(
                "Colab sync: Final global_results.json synced to Google Drive.",
                flush=True,
            )
        except Exception as e:
            print(
                f"Colab sync warning: failed to sync final global results: {e}",
                flush=True,
            )

    if args.gcs_bucket:
        safe_gcs_upload(
            global_path, args.gcs_bucket, "results/global_results.json", gcs_client
        )

    print(f"Completed {executed_count} experiments", flush=True)
    print(
        f"Experiment wall time {round((time.time() - run_start)/3600, 1)} hours {int(time.time() - run_start)}s",
        flush=True,
    )
    for name, res in global_results.items():
        st = res.get("status", "SUCCESS")
        cs = res.get("best_cal_score", 0)
        wt = res.get("wall_time_seconds", 0)
        pn_auc = res.get("physionet22_val", {}).get("auc", "-")
        ohh_auc = res.get("OHH-2025", {}).get("auc", "-")
        print(
            f"  {name:35s} status {st:7s}, calibration {cs:.4f}, CirCor validation AUROC {pn_auc}, OHH-2025 AUROC {ohh_auc}, {wt:.0f} s",
            flush=True,
        )

    total_time = time.time() - run_start
    print(
        f"\nTotal wall time: {total_time/3600:.1f} hours ({int(total_time)} s)",
        flush=True,
    )
    failed = [name for name, res in global_results.items() if res.get("status") != "SUCCESS"]
    if failed:
        print(f"Failed experiments: {', '.join(failed)}", flush=True)
        sys.exit(1)


# Data loading, preprocessing, augmentation, training and evaluation
DEBUG_MODE = False
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_CI = 0.95
BOOTSTRAP_SEED = 42


@dataclass
class TrainConfig:
    data_root: str
    output_dir: str
    model_name: str
    seed: int
    max_trials: int
    patience_trials: int
    epochs: int
    feature_cfg: "FeatureConfig"
    max_length: int
    ohh_folder: str = None


@dataclass
class FeatureConfig:
    sample_rate: int = 16000
    normalize: bool = True
    remove_dc: bool = True
    pre_emphasis: float = 0.97
    bandpass_low: float = 20.0
    bandpass_high: float = 1200.0
    rms_normalize: bool = True
    rms_target: float = 0.1
    trim_silence: bool = True
    trim_db: float = -40.0
    max_duration_seconds: float = 0.0
    use_spec_augment: bool = False
    spec_freq_mask: int = 12
    spec_time_mask: int = 48
    spec_cardiac_constrained: bool = (
        False
    )
    use_lung_noise: bool = False
    use_polarity_flip: bool = False
    use_gain_jitter: bool = False
    gain_jitter_range: float = 0.3
    use_hpss_eq: bool = False
    use_mixup: bool = False
    mixup_alpha: float = 0.4
    use_cardiac_crop: bool = False
    use_resp_am: bool = False
    resp_am_depth: float = 0.3
    use_quality_weight: bool = False
    quality_weight_min: float = 0.5
    lambda_val: float = None
    noise_files: list = None
    is_train: bool = False


class FeatureDataset:
    def __init__(self, records: List[Tuple], is_train: bool = False) -> None:
        self.records = records
        self.is_train = is_train

    def to_hf_dataset(self) -> Dataset:
        data = []
        for r in self.records:
            item = {"is_train": self.is_train}
            if len(r) == 2:
                item.update({"rel_path": r[0], "label": r[1]})
            elif len(r) == 3 and isinstance(r[2], bytes):
                item.update({"rel_path": r[0], "label": r[1], "audio_bytes": r[2]})
            elif len(r) == 3 and not isinstance(r[2], bytes):
                item.update({"rel_path": r[0], "label": r[1], "patient_id": r[2]})
            elif len(r) == 4:
                item.update(
                    {
                        "rel_path": r[0],
                        "label": r[1],
                        "patient_id": r[2],
                        "audio_bytes": r[3],
                    }
                )
            data.append(item)
        return Dataset.from_list(data)


def setup_logging() -> None:
    logger.remove()
    logger.add(
        lambda msg: print(msg, end=""),
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )


def set_seed(seed: int) -> None:
    logger.info("Setting random seed: {}", seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if not torch.backends.mps.is_available():
        torch.use_deterministic_algorithms(True, warn_only=True)


def is_under_dir(rel_path: str, dir_prefix: str) -> bool:
    return rel_path.replace("\\\\", "/").startswith(dir_prefix.rstrip("/") + "/")


def label_from_path(rel_path: str) -> Optional[int]:
    if "/Abnormal/" in rel_path.replace("\\\\", "/"):
        return 1
    if "/Normal/" in rel_path.replace("\\\\", "/"):
        return 0
    return None


def extract_patient_id(rel_path: str, base_dir: str) -> Optional[str]:
    norm = rel_path.replace("\\\\", "/")
    prefix = base_dir.rstrip("/") + "/"
    if not norm.startswith(prefix):
        return None
    remainder = norm[len(prefix) :]
    parts = remainder.split("/")
    if len(parts) < 2:
        return None
    return parts[0]


def build_records(
    data_root: str,
) -> Tuple[List[Tuple], List[Tuple]]:
    db_path = _locate_db(data_root)
    if db_path and os.path.exists(db_path):
        logger.info("Found Kaggle SQLite DB. Loading data directly from database...")
        import sqlite3

        conn = sqlite3.connect(db_path, uri=True)
        c = conn.cursor()

        c.execute(
            "SELECT patient_id, MAX(has_murmur) FROM audio_info WHERE project_name = 'physionet22' COLLATE NOCASE GROUP BY patient_id"
        )
        all_p = c.fetchall()

        patient_rng = random.Random(42)
        murmur_p = [p for p in all_p if p[1] == 1]
        normal_p = [p for p in all_p if p[1] == 0]
        patient_rng.shuffle(murmur_p)
        patient_rng.shuffle(normal_p)
        m_split = int(len(murmur_p) * 0.8)
        n_split = int(len(normal_p) * 0.8)
        train_patients = set(p[0] for p in (murmur_p[:m_split] + normal_p[:n_split]))
        val_patients = set(p[0] for p in (murmur_p[m_split:] + normal_p[n_split:]))

        c.execute("""
            SELECT a.uuid, a.patient_id, a.has_murmur, b.audio_file 
            FROM audio_info a 
            JOIN audio_raw_zstd b ON a.uuid = b.uuid 
            WHERE a.project_name = 'physionet22' COLLATE NOCASE
        """)
        all_rows = c.fetchall()

        train_records = []
        val_records = []
        for row in all_rows:
            uuid_str, patient_id, label, audio_zstd = row
            if patient_id in train_patients:
                train_records.append((uuid_str, label, audio_zstd))
            elif patient_id in val_patients:
                val_records.append((uuid_str, label, patient_id, audio_zstd))

        logger.info("Train records: {}", len(train_records))
        logger.info("Val records: {}", len(val_records))
        return train_records, val_records

    raise FileNotFoundError(f"Kaggle SQLite DB not found at {db_path}")


class NoiseMixingError(RuntimeError):
    pass


def load_audio(path: str) -> Tuple[torch.Tensor, int]:
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.T.copy())
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform, sr


def resample_if_needed(
    waveform: torch.Tensor, orig_sr: int, target_sr: int
) -> torch.Tensor:
    if orig_sr == target_sr:
        return waveform
    return torchaudio.functional.resample(waveform, orig_sr, target_sr)


def normalize_waveform(waveform: torch.Tensor) -> torch.Tensor:
    max_val = waveform.abs().max()
    if max_val > 0:
        return waveform / max_val
    return waveform


def remove_dc_offset(waveform: torch.Tensor) -> torch.Tensor:
    return waveform - waveform.mean(dim=1, keepdim=True)


def apply_pre_emphasis(waveform: torch.Tensor, coeff: float) -> torch.Tensor:
    if coeff <= 0:
        return waveform
    filtered = waveform.clone()
    filtered[:, 1:] = waveform[:, 1:] - coeff * waveform[:, :-1]
    return filtered


def apply_bandpass(
    waveform: torch.Tensor, sample_rate: int, low_hz: float, high_hz: float
) -> torch.Tensor:
    if low_hz and low_hz > 0:
        waveform = torchaudio.functional.highpass_biquad(waveform, sample_rate, low_hz)
    if high_hz and high_hz > 0 and high_hz < sample_rate / 2:
        waveform = torchaudio.functional.lowpass_biquad(waveform, sample_rate, high_hz)
    return waveform


def rms_normalize(waveform: torch.Tensor, target_rms: float) -> torch.Tensor:
    if target_rms <= 0:
        return waveform
    rms = torch.sqrt(torch.mean(waveform**2))
    if rms > 0:
        return waveform * (target_rms / rms)
    return waveform


def trim_silence(waveform: torch.Tensor, trim_db: float) -> torch.Tensor:
    if trim_db >= 0:
        return waveform
    max_val = waveform.abs().max()
    if max_val == 0:
        return waveform
    threshold = max_val * (10 ** (trim_db / 20))
    mask = (waveform.abs() >= threshold).any(dim=0)
    if not mask.any():
        return waveform
    indices = mask.nonzero(as_tuple=False).squeeze(1)
    start = int(indices[0].item())
    end = int(indices[-1].item()) + 1
    return waveform[:, start:end]


def crop_max_duration(
    waveform: torch.Tensor, sample_rate: int, max_seconds: float
) -> torch.Tensor:
    if max_seconds <= 0:
        return waveform
    max_samples = int(max_seconds * sample_rate)
    if waveform.size(1) > max_samples:
        return waveform[:, :max_samples]
    return waveform


def _cardiac_envelope(
    x: np.ndarray, sample_rate: int, env_sr: int = 200
) -> Tuple[np.ndarray, int]:
    """Rectified, smoothed, decimated amplitude envelope for cheap cycle analysis."""
    win = max(1, int(0.05 * sample_rate))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    env = np.convolve(np.abs(x), kernel, mode="same")
    step = max(1, sample_rate // env_sr)
    return env[::step].astype(np.float32), step


def _envelope_band_autocorr(
    env_ds: np.ndarray,
    step: int,
    sample_rate: int,
    hr_min_bpm: float = 30.0,
    hr_max_bpm: float = 220.0,
):
    """Autocorrelation of the zero-mean envelope and the lag window for the heart-rate band."""
    e = env_ds - env_ds.mean()
    if e.size < 8 or not np.any(e):
        return None
    n = int(2 ** np.ceil(np.log2(e.size * 2)))
    spec = np.fft.rfft(e, n)
    ac = np.fft.irfft(spec * np.conj(spec), n)[: e.size]
    env_sr = sample_rate / float(step)
    lo = int(env_sr * 60.0 / hr_max_bpm)
    hi = min(int(env_sr * 60.0 / hr_min_bpm), ac.size - 1)
    if hi <= lo + 1:
        return None
    return ac, lo, hi


def _estimate_cycle_length(
    env_ds: np.ndarray,
    step: int,
    sample_rate: int,
    hr_min_bpm: float = 30.0,
    hr_max_bpm: float = 220.0,
) -> Optional[int]:
    """Estimate the cardiac cycle length in samples from the envelope autocorrelation (30-220 bpm)."""
    res = _envelope_band_autocorr(env_ds, step, sample_rate, hr_min_bpm, hr_max_bpm)
    if res is None:
        return None
    ac, lo, hi = res
    lag = lo + int(np.argmax(ac[lo:hi]))
    if lag <= 0:
        return None
    return lag * step


def _rhythmicity_score(
    x: np.ndarray,
    sample_rate: int,
    hr_min_bpm: float = 30.0,
    hr_max_bpm: float = 220.0,
) -> Optional[float]:
    """Recording-quality score in [0, 1]: the normalized envelope-autocorrelation peak in the heart-rate band."""
    env_ds, step = _cardiac_envelope(np.asarray(x, dtype=np.float32), sample_rate)
    res = _envelope_band_autocorr(env_ds, step, sample_rate, hr_min_bpm, hr_max_bpm)
    if res is None:
        return None
    ac, lo, hi = res
    if ac[0] <= 0:
        return None
    peak = float(ac[lo:hi].max() / ac[0])
    return float(min(1.0, max(0.0, peak)))


def crop_cardiac_cycles(
    waveform: torch.Tensor,
    sample_rate: int,
    target_len: int,
    rng: np.random.Generator,
    hr_min_bpm: float = 30.0,
    hr_max_bpm: float = 220.0,
) -> torch.Tensor:
    """Random crop aligned to whole cardiac cycles (training only)."""
    total = int(waveform.shape[-1])
    if target_len <= 0 or total <= target_len:
        return waveform

    x = waveform.squeeze(0).detach().cpu().numpy().astype(np.float32)
    env_ds, step = _cardiac_envelope(x, sample_rate)
    period = _estimate_cycle_length(env_ds, step, sample_rate, hr_min_bpm, hr_max_bpm)

    if period is not None and 0 < period <= target_len:
        n_cycles = max(1, target_len // period)
        crop_len = min(total, n_cycles * period)
    else:
        crop_len = target_len

    max_start = total - crop_len
    if max_start <= 0:
        return waveform

    start = None
    if period is not None and period > 0:
        try:
            min_dist = max(1, int(0.6 * period / step))
            peaks, _ = scipy.signal.find_peaks(env_ds, distance=min_dist)
            onsets = peaks * step
            onsets = onsets[onsets <= max_start]
            if onsets.size:
                start = int(onsets[int(rng.integers(0, onsets.size))])
        except Exception:
            start = None

    if start is None:
        start = int(rng.integers(0, max_start + 1))

    return waveform[:, start : start + crop_len]


def apply_respiratory_am(
    waveform: torch.Tensor,
    sample_rate: int,
    rng: np.random.Generator,
    depth: float = 0.3,
    rate_min_bpm: float = 12.0,
    rate_max_bpm: float = 20.0,
) -> torch.Tensor:
    """Respiratory amplitude modulation (training only)."""
    if depth <= 0:
        return waveform
    total = int(waveform.shape[-1])
    if total <= 0:
        return waveform
    rate_hz = float(rng.uniform(rate_min_bpm, rate_max_bpm)) / 60.0
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    t = np.arange(total, dtype=np.float32) / float(sample_rate)
    mod = (1.0 + float(depth) * np.sin(2.0 * np.pi * rate_hz * t + phase)).astype(
        np.float32
    )
    return waveform * torch.from_numpy(mod).to(waveform.dtype)


def apply_hpss_eq(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """HPSS with parametric band equalization."""
    try:
        import librosa
    except ImportError:
        return waveform

    wav_np = waveform.squeeze(0).numpy()

    h, p = librosa.effects.hpss(wav_np, margin=1.0)

    alpha = random.uniform(0.8, 1.2)
    beta = random.uniform(0.8, 1.2)
    wav_aug = (alpha * h) + (beta * p)

    num_bands = random.randint(1, 2)
    for _ in range(num_bands):
        fc = random.uniform(50.0, 1000.0)
        gain_db = random.uniform(-3.0, 3.0)
        Q = random.uniform(1.0, 3.0)

        w0 = fc / (sample_rate / 2.0)
        if w0 >= 1.0 or w0 <= 0.0:
            continue

        b, a = scipy.signal.iirpeak(w0, Q)

        gain_linear = 10.0 ** (gain_db / 20.0)
        filtered = scipy.signal.lfilter(b, a, wav_aug)
        wav_aug = wav_aug + filtered * (gain_linear - 1.0)

    if np.any(np.isnan(wav_aug)) or np.any(np.isinf(wav_aug)):
        return waveform

    return torch.from_numpy(wav_aug.astype(np.float32)).unsqueeze(0)


class DataCollatorAST:
    def __init__(
        self,
        feature_extractor: AutoFeatureExtractor,
        data_root: str,
        cfg: FeatureConfig,
        max_length: int,
        seed: int = 42,
    ) -> None:
        self.feature_extractor = feature_extractor
        self.data_root = data_root
        self.cfg = cfg
        self.max_length = max_length
        self._rng = np.random.default_rng(seed)

    def _prepare_waveform(self, item: Dict[str, object]) -> Optional[np.ndarray]:
        try:
            if "audio_bytes" in item:
                import io
                import soundfile as sf

                dctx = zstd.ZstdDecompressor()
                raw_wav = dctx.decompress(item["audio_bytes"])
                data, orig_sr = sf.read(io.BytesIO(raw_wav))
                if data.ndim > 1:
                    data = np.mean(data, axis=1)
                waveform = torch.from_numpy(data).float().unsqueeze(0)
            else:
                path = os.path.join(self.data_root, item["rel_path"])
                waveform, orig_sr = load_audio(path)

            waveform = resample_if_needed(waveform, orig_sr, self.cfg.sample_rate)
            if self.cfg.remove_dc:
                waveform = remove_dc_offset(waveform)

            is_train = item.get("is_train", False)

            if is_train and self.cfg.use_gain_jitter:
                if random.random() < 0.5:
                    r = self.cfg.gain_jitter_range
                    gain = random.uniform(1.0 - r, 1.0 + r)
                    waveform = waveform * gain

            if is_train and self.cfg.use_hpss_eq:
                if random.random() < 0.5:
                    waveform = apply_hpss_eq(waveform, self.cfg.sample_rate)

            waveform = apply_bandpass(
                waveform,
                self.cfg.sample_rate,
                self.cfg.bandpass_low,
                self.cfg.bandpass_high,
            )
            waveform = apply_pre_emphasis(waveform, self.cfg.pre_emphasis)
            if self.cfg.trim_silence:
                waveform = trim_silence(waveform, self.cfg.trim_db)
            if (
                is_train
                and self.cfg.use_cardiac_crop
                and self.cfg.max_duration_seconds > 0
            ):
                target_len = int(
                    round(self.cfg.max_duration_seconds * self.cfg.sample_rate)
                )
                waveform = crop_cardiac_cycles(
                    waveform, self.cfg.sample_rate, target_len, self._rng
                )
            else:
                waveform = crop_max_duration(
                    waveform, self.cfg.sample_rate, self.cfg.max_duration_seconds
                )
            if self.cfg.normalize:
                waveform = normalize_waveform(waveform)
            if self.cfg.rms_normalize:
                waveform = rms_normalize(waveform, self.cfg.rms_target)

            if is_train and self.cfg.use_lung_noise and self.cfg.noise_files:
                noise_path = random.choice(self.cfg.noise_files)
                try:
                    noise_wav, n_sr = load_audio(noise_path)
                    noise_wav = resample_if_needed(
                        noise_wav, n_sr, self.cfg.sample_rate
                    )
                    if self.cfg.remove_dc:
                        noise_wav = remove_dc_offset(noise_wav)
                    noise_wav = apply_bandpass(
                        noise_wav,
                        self.cfg.sample_rate,
                        self.cfg.bandpass_low,
                        self.cfg.bandpass_high,
                    )
                    noise_wav = apply_pre_emphasis(noise_wav, self.cfg.pre_emphasis)
                    if self.cfg.rms_normalize:
                        noise_wav = rms_normalize(noise_wav, self.cfg.rms_target)

                    if noise_wav.shape[-1] < waveform.shape[-1]:
                        pad_amt = waveform.shape[-1] - noise_wav.shape[-1]
                        noise_wav = F.pad(noise_wav, (0, pad_amt))
                    else:
                        noise_wav = noise_wav[:, : waveform.shape[-1]]

                    l_val = (
                        self.cfg.lambda_val
                        if self.cfg.lambda_val is not None
                        else random.choice([0.0, 0.25, 0.5, 1.0, 5.0, 10.0])
                    )
                    waveform = waveform + noise_wav * (l_val / 10.0)

                    if self.cfg.normalize:
                        waveform = normalize_waveform(waveform)
                    if self.cfg.rms_normalize:
                        waveform = rms_normalize(waveform, self.cfg.rms_target)
                except Exception as ne:
                    raise NoiseMixingError(f"noise mixing failed for {noise_path}: {ne}") from ne

            if is_train and self.cfg.use_polarity_flip:
                if random.random() < 0.5:
                    waveform = waveform * -1.0

            if is_train and self.cfg.use_resp_am:
                if self._rng.random() < 0.5:
                    waveform = apply_respiratory_am(
                        waveform,
                        self.cfg.sample_rate,
                        self._rng,
                        depth=self.cfg.resp_am_depth,
                    )

            if waveform.shape[-1] < 1600:
                return np.zeros(16000, dtype=np.float32)

            return waveform.squeeze(0).numpy()
        except NoiseMixingError:
            raise
        except Exception as e:
            logger.warning(
                "Failed to load audio for {}: {}", item.get("rel_path", "unknown"), e
            )
            return np.zeros(16000, dtype=np.float32)

    def __call__(self, features: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        valid_features = []
        inputs = []
        for f in features:
            arr = self._prepare_waveform(f)
            if arr is not None:
                if arr.size == 0:
                    arr = np.zeros(16000, dtype=np.float32)
                inputs.append(arr)
                valid_features.append(f)

        if not inputs:
            inputs = [np.zeros(16000, dtype=np.float32)]
            valid_features = [
                features[0] if features else {"label": 0, "rel_path": "dummy"}
            ]

        batch = self.feature_extractor(
            inputs,
            sampling_rate=self.cfg.sample_rate,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )

        if self.cfg.use_spec_augment:
            if any(f.get("is_train", False) for f in valid_features):
                input_values = batch["input_values"].clone()
                for i, f in enumerate(valid_features):
                    if f.get("is_train", False):
                        if random.random() < 0.5:
                            f_max = self.cfg.spec_freq_mask
                            if self.cfg.spec_cardiac_constrained:
                                CARDIAC_MAX_BIN = 52
                                f_mask = random.randint(0, min(f_max, CARDIAC_MAX_BIN))
                                f0 = random.randint(0, CARDIAC_MAX_BIN - f_mask)
                            else:
                                f_mask = random.randint(0, f_max)
                                f0 = random.randint(0, 128 - f_mask)
                            input_values[i, :, f0 : f0 + f_mask] = 0
                        if random.random() < 0.5:
                            t_max = self.cfg.spec_time_mask
                            t_mask = random.randint(0, t_max)
                            t0 = random.randint(0, 1024 - t_mask)
                            input_values[i, t0 : t0 + t_mask, :] = 0
                batch["input_values"] = input_values

        is_any_train = any(f.get("is_train", False) for f in valid_features)
        if self.cfg.use_mixup and is_any_train and len(valid_features) > 1:
            lam = np.random.beta(self.cfg.mixup_alpha, self.cfg.mixup_alpha)
            batch_size = batch["input_values"].size(0)
            index = torch.randperm(batch_size)
            batch["input_values"] = (
                lam * batch["input_values"] + (1 - lam) * batch["input_values"][index]
            )
            hard = torch.tensor(
                [f.get("label", 0) for f in valid_features], dtype=torch.long
            )
            y_onehot = F.one_hot(hard, num_classes=2).float()
            y_mixed = lam * y_onehot + (1 - lam) * y_onehot[index]
            batch["labels"] = y_mixed
        else:
            labels = torch.tensor(
                [f.get("label", 0) for f in valid_features], dtype=torch.long
            )
            batch["labels"] = labels

        if self.cfg.use_quality_weight and is_any_train:
            wmin = float(self.cfg.quality_weight_min)
            weights = []
            for arr, f in zip(inputs, valid_features):
                if f.get("is_train", False):
                    r = _rhythmicity_score(arr, self.cfg.sample_rate)
                    r = 1.0 if r is None else r
                    weights.append(wmin + (1.0 - wmin) * r)
                else:
                    weights.append(1.0)
            w = torch.tensor(weights, dtype=torch.float32)
            w = w * (w.numel() / w.sum().clamp_min(1e-8))
            batch["sample_weight"] = w

        return batch


class DataCollatorASTRaw:
    """Collator for the "00_dryrun_audioset_zeroshot" experiment only."""

    def __init__(
        self,
        feature_extractor: AutoFeatureExtractor,
        data_root: str,
        sample_rate: int = 16000,
        max_length: int = 1024,
    ) -> None:
        self.feature_extractor = feature_extractor
        self.data_root = data_root
        self.sample_rate = sample_rate
        self.max_length = max_length

    def _load_raw_waveform(self, item: Dict[str, object]) -> np.ndarray:
        try:
            if "audio_bytes" in item:
                import io
                import soundfile as sf

                dctx = zstd.ZstdDecompressor()
                raw_wav = dctx.decompress(item["audio_bytes"])
                data, orig_sr = sf.read(io.BytesIO(raw_wav))
                if data.ndim > 1:
                    data = np.mean(data, axis=1)
                waveform = torch.from_numpy(data).float().unsqueeze(0)
            else:
                path = os.path.join(self.data_root, item["rel_path"])
                waveform, orig_sr = load_audio(path)

            waveform = resample_if_needed(waveform, orig_sr, self.sample_rate)
            if waveform.shape[-1] < 1600:
                return np.zeros(16000, dtype=np.float32)
            return waveform.squeeze(0).numpy()
        except Exception as e:
            logger.warning(
                "[zero-shot] Failed to load audio for {}: {}",
                item.get("rel_path", "unknown"),
                e,
            )
            return np.zeros(16000, dtype=np.float32)

    def __call__(self, features: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        if not features:
            features = [{"label": 0, "rel_path": "dummy"}]
        inputs = [self._load_raw_waveform(f) for f in features]

        batch = self.feature_extractor(
            inputs,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )
        batch["labels"] = torch.tensor(
            [f.get("label", 0) for f in features], dtype=torch.long
        )
        return batch


class MetricsCheckpointCallback(TrainerCallback):
    """Saves validation metrics and checkpoint information to a CSV file."""

    def __init__(self, csv_path: str, calibrated_score_lambda: float) -> None:
        self.csv_path = csv_path
        self.calibrated_score_lambda = calibrated_score_lambda
        self.pending_metrics = None
        self._write_header()

    def _write_header(self) -> None:
        """Write CSV header if file doesn't exist."""
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "epoch",
                        "step",
                        "checkpoint_path",
                        "eval_loss",
                        "eval_accuracy",
                        "eval_mcc",
                        "eval_sensitivity",
                        "eval_specificity",
                        "eval_auc_roc",
                        "eval_auc_pr",
                        "eval_brier",
                        "eval_calibrated_score",
                        "timestamp",
                    ]
                )
            logger.info("Created metrics CSV file: {}", self.csv_path)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Store metrics temporarily - will be written in on_save."""
        if metrics is None:
            return

        eval_auc_pr = metrics.get("eval_auc_pr")
        eval_brier = metrics.get("eval_brier")
        if eval_auc_pr is not None and eval_brier is not None:
            calibrated_score = float(
                eval_auc_pr
            ) - self.calibrated_score_lambda * float(eval_brier)
            metrics["eval_calibrated_score"] = calibrated_score
            mlflow.log_metric(
                "eval_calibrated_score", calibrated_score, step=state.global_step
            )

        self.pending_metrics = {
            "epoch": int(state.epoch) if hasattr(state, "epoch") else 0,
            "step": state.global_step,
            "metrics": metrics,
            "timestamp": datetime.now().isoformat(),
        }
        logger.info("Metrics captured for step {}", state.global_step)

    def on_save(self, args, state, control, **kwargs):
        """Write metrics to CSV when checkpoint is saved."""
        if self.pending_metrics is None:
            return

        checkpoint_name = f"checkpoint-{state.global_step}"

        candidates = []

        candidates.append(os.path.join(args.output_dir, checkpoint_name))

        if os.path.exists(args.output_dir):
            for d in os.listdir(args.output_dir):
                if d.startswith("run-"):
                    run_dir = os.path.join(args.output_dir, d)
                    if os.path.isdir(run_dir):
                        candidates.append(os.path.join(run_dir, checkpoint_name))

        existing_candidates = [p for p in candidates if os.path.isdir(p)]

        if existing_candidates:
            existing_candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            checkpoint_path = existing_candidates[0]
        else:
            checkpoint_path = os.path.join(args.output_dir, checkpoint_name)

        metrics = self.pending_metrics["metrics"]
        epoch = self.pending_metrics["epoch"]
        step = self.pending_metrics["step"]
        timestamp = self.pending_metrics["timestamp"]

        eval_loss = metrics.get("eval_loss", "")
        eval_accuracy = metrics.get("eval_accuracy", "")
        eval_mcc = metrics.get("eval_mcc", "")
        eval_sensitivity = metrics.get("eval_sensitivity", "")
        eval_specificity = metrics.get("eval_specificity", "")
        eval_auc_roc = metrics.get("eval_auc_roc", "")
        eval_auc_pr = metrics.get("eval_auc_pr", "")
        eval_brier = metrics.get("eval_brier", "")
        eval_calibrated_score = metrics.get("eval_calibrated_score", "")

        with open(self.csv_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    step,
                    checkpoint_path,
                    eval_loss,
                    eval_accuracy,
                    eval_mcc,
                    eval_sensitivity,
                    eval_specificity,
                    eval_auc_roc,
                    eval_auc_pr,
                    eval_brier,
                    eval_calibrated_score,
                    timestamp,
                ]
            )

        logger.info(
            "Wrote metrics to CSV for step {} with checkpoint: {}",
            step,
            checkpoint_path,
        )
        self.pending_metrics = None


class OptunaMLflowRunCallback(TrainerCallback):
    def __init__(self, study_name: str) -> None:
        self.study_name = study_name

    def on_train_begin(self, args, state, control, **kwargs):
        trial_name = getattr(state, "trial_name", None)
        if trial_name is not None:
            mlflow.set_tag("optuna_trial", str(trial_name))
            mlflow.set_tag("optuna_study", self.study_name)
            logger.info("Tagged MLflow run with trial info: {}", trial_name)

    def on_train_end(self, args, state, control, **kwargs):
        trial_name = getattr(state, "trial_name", None)
        checkpoint = getattr(state, "best_model_checkpoint", None)

        logger.info("Trial: {}, Checkpoint: {}", trial_name, checkpoint)

        if checkpoint:
            mlflow.log_param("best_checkpoint", checkpoint)
            logger.info(
                "Logged best_checkpoint for trial '{}' to MLflow: {}",
                trial_name,
                checkpoint,
            )
        else:
            logger.warning(
                "No best_model_checkpoint available for trial '{}'", trial_name
            )


def compute_patient_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    rel_paths: List[str],
    val_records: List[Tuple],
    patient_aggregation: str = "topk_mean",
    patient_top_k: int = 2,
    apply_temperature_scaling: bool = False,
    temperature_min: float = 0.8,
    temperature_max: float = 3.0,
    temperature_steps: int = 25,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
    ci: float = BOOTSTRAP_CI,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, float]:
    def _build_patient_targets_and_scores(
        probabilities: np.ndarray,
    ) -> Tuple[List[int], List[int], List[float]]:
        patient_prob_lists: Dict[str, List[float]] = {}
        patient_labels: Dict[str, int] = {}
        lookup = {r[0]: (r[1], r[2]) for r in val_records}

        for rel_path, prob in zip(rel_paths, probabilities):
            match = lookup.get(rel_path)
            if match is None:
                continue
            label, patient_id = match
            patient_labels[patient_id] = label
            patient_prob_lists.setdefault(patient_id, []).append(float(prob))

        def _aggregate_patient_probability(values: List[float]) -> float:
            if not values:
                return 0.0
            if patient_aggregation == "max":
                return float(max(values))
            if patient_aggregation == "topk_mean":
                k = max(1, min(patient_top_k, len(values)))
                top_values = sorted(values, reverse=True)[:k]
                return float(np.mean(top_values))
            raise ValueError(
                "Unsupported patient_aggregation: "
                f"{patient_aggregation}. Use 'topk_mean' or 'max'."
            )

        y_true_local: List[int] = []
        y_pred_local: List[int] = []
        y_score_local: List[float] = []
        for patient_id, probs_for_patient in patient_prob_lists.items():
            prob = _aggregate_patient_probability(probs_for_patient)
            y_true_local.append(patient_labels[patient_id])
            y_pred_local.append(1 if prob >= 0.5 else 0)
            y_score_local.append(prob)
        return y_true_local, y_pred_local, y_score_local

    def _pick_temperature() -> float:
        if not apply_temperature_scaling:
            return 1.0
        if temperature_steps < 2 or temperature_max <= temperature_min:
            return 1.0

        candidate_temperatures = np.linspace(
            temperature_min,
            temperature_max,
            temperature_steps,
        )
        best_temperature = 1.0
        best_brier = float("inf")

        for temperature in candidate_temperatures:
            scaled_probs = torch.softmax(
                torch.tensor(logits, dtype=torch.float32) / float(temperature),
                dim=-1,
            )[:, 1].numpy()
            y_true_local, _, y_score_local = _build_patient_targets_and_scores(
                scaled_probs
            )
            if not y_true_local:
                continue
            brier_val = float(brier_score_loss(y_true_local, y_score_local))
            if brier_val < best_brier:
                best_brier = brier_val
                best_temperature = float(temperature)

        return best_temperature

    temperature = _pick_temperature()
    probs = torch.softmax(
        torch.tensor(logits, dtype=torch.float32) / temperature,
        dim=-1,
    )[:, 1].numpy()

    y_true, y_pred, y_score = _build_patient_targets_and_scores(probs)

    if not y_true:
        return {
            "mcc": 0.0,
            "accuracy": 0.0,
            "sensitivity": 0.0,
            "specificity": 0.0,
            "auc_roc": 0.0,
            "auc_pr": 0.0,
            "brier": 0.0,
            "temperature": temperature,
            "mcc_ci_low": 0.0,
            "mcc_ci_high": 0.0,
            "accuracy_ci_low": 0.0,
            "accuracy_ci_high": 0.0,
            "sensitivity_ci_low": 0.0,
            "sensitivity_ci_high": 0.0,
            "specificity_ci_low": 0.0,
            "specificity_ci_high": 0.0,
            "auc_roc_ci_low": 0.0,
            "auc_roc_ci_high": 0.0,
            "auc_pr_ci_low": 0.0,
            "auc_pr_ci_high": 0.0,
            "brier_ci_low": 0.0,
            "brier_ci_high": 0.0,
        }

    mcc = float(matthews_corrcoef(y_true, y_pred))
    accuracy = float(accuracy_score(y_true, y_pred))
    pos_total = sum(1 for y in y_true if y == 1)
    neg_total = sum(1 for y in y_true if y == 0)
    true_pos = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 1)
    true_neg = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 0)
    sensitivity = float(true_pos / pos_total) if pos_total > 0 else 0.0
    specificity = float(true_neg / neg_total) if neg_total > 0 else 0.0
    if len(set(y_true)) < 2:
        auc_roc = 0.0
        auc_pr = 0.0
    else:
        auc_roc = float(roc_auc_score(y_true, y_score))
        auc_pr = float(average_precision_score(y_true, y_score))
    brier = float(brier_score_loss(y_true, y_score)) if y_true else 0.0

    rng = np.random.default_rng(seed)
    indices = np.arange(len(y_true))
    alpha = (1.0 - ci) / 2.0

    def _metric_dict(y_t, y_p, y_s) -> Dict[str, float]:
        mcc_val = float(matthews_corrcoef(y_t, y_p))
        acc_val = float(accuracy_score(y_t, y_p))
        pos_total = sum(1 for y in y_t if y == 1)
        neg_total = sum(1 for y in y_t if y == 0)
        true_pos = sum(1 for y, p in zip(y_t, y_p) if y == 1 and p == 1)
        true_neg = sum(1 for y, p in zip(y_t, y_p) if y == 0 and p == 0)
        sens_val = float(true_pos / pos_total) if pos_total > 0 else 0.0
        spec_val = float(true_neg / neg_total) if neg_total > 0 else 0.0
        if len(set(y_t)) < 2:
            auc_val = 0.0
            auc_pr_val = 0.0
        else:
            auc_val = float(roc_auc_score(y_t, y_s))
            auc_pr_val = float(average_precision_score(y_t, y_s))
        brier_val = float(brier_score_loss(y_t, y_s)) if y_t else 0.0
        return {
            "mcc": mcc_val,
            "accuracy": acc_val,
            "sensitivity": sens_val,
            "specificity": spec_val,
            "auc_roc": auc_val,
            "auc_pr": auc_pr_val,
            "brier": brier_val,
        }

    bootstrap_metrics = {
        "mcc": [],
        "accuracy": [],
        "sensitivity": [],
        "specificity": [],
        "auc_roc": [],
        "auc_pr": [],
        "brier": [],
    }
    for _ in range(bootstrap_samples):
        sample_idx = rng.choice(indices, size=len(indices), replace=True)
        y_t = [y_true[i] for i in sample_idx]
        y_p = [y_pred[i] for i in sample_idx]
        y_s = [y_score[i] for i in sample_idx]
        vals = _metric_dict(y_t, y_p, y_s)
        for key in bootstrap_metrics:
            bootstrap_metrics[key].append(vals[key])

    ci_bounds = {}
    for key, values in bootstrap_metrics.items():
        lower = float(np.quantile(values, alpha))
        upper = float(np.quantile(values, 1.0 - alpha))
        ci_bounds[f"{key}_ci_low"] = lower
        ci_bounds[f"{key}_ci_high"] = upper

    return {
        "mcc": mcc,
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "brier": brier,
        "temperature": temperature,
        **ci_bounds,
    }


def build_datasets(
    train_records: List[Tuple[str, int]],
    val_records: List[Tuple],
) -> Tuple[Dataset, Dataset, List[str]]:
    logger.info("Building Hugging Face datasets")
    if DEBUG_MODE:
        logger.info("DEBUG_MODE enabled: sampling 100 train and 100 validation records")
        random.seed(42)
        if len(train_records) > 100:
            train_records = random.sample(train_records, 100)
        if len(val_records) > 100:
            val_records = random.sample(val_records, 100)
    train_dataset = FeatureDataset(train_records, is_train=True).to_hf_dataset()
    val_records_flat = []
    for r in val_records:
        if len(r) == 4:
            val_records_flat.append((r[0], r[1], r[3]))
        else:
            val_records_flat.append((r[0], r[1]))
    val_dataset = FeatureDataset(val_records_flat, is_train=False).to_hf_dataset()
    val_rel_paths = [r[0] for r in val_records]
    return train_dataset, val_dataset, val_rel_paths


from transformers import TrainerCallback


class ProgressiveUnfreezeCallback(TrainerCallback):
    def __init__(self, unfreeze_epoch: int = 3, lr_ratio: float = 0.1):
        self.unfreeze_epoch = unfreeze_epoch
        self.lr_ratio = lr_ratio
        self.unfrozen = False

    def on_epoch_begin(
        self,
        args,
        state,
        control,
        model=None,
        optimizer=None,
        lr_scheduler=None,
        **kwargs,
    ):
        if state.epoch >= self.unfreeze_epoch and not self.unfrozen:
            logger.info(
                f"[ProgressiveUnfreezeCallback] Epoch {state.epoch}: unfreezing the top 2 AST layers."
            )
            new_params = []

            unwrapped_model = getattr(model, "module", model)
            unwrapped_model = getattr(unwrapped_model, "_orig_mod", unwrapped_model)

            if hasattr(unwrapped_model, "audio_spectrogram_transformer"):
                backbone = unwrapped_model.audio_spectrogram_transformer
                blocks = backbone.layers if hasattr(backbone, "layers") else backbone.encoder.layer
                for layer in blocks[-2:]:
                    for p in layer.parameters():
                        p.requires_grad = True
                        new_params.append(p)

            if new_params and optimizer is not None:
                new_lr = args.learning_rate * self.lr_ratio
                optimizer.add_param_group({"params": new_params, "lr": new_lr})
                logger.info(
                    f"Added {len(new_params)} parameters to optimizer with base lr={new_lr}"
                )

                if lr_scheduler is not None:
                    if hasattr(lr_scheduler, "base_lrs"):
                        lr_scheduler.base_lrs.append(new_lr)
                    if (
                        hasattr(lr_scheduler, "lr_lambdas")
                        and len(lr_scheduler.lr_lambdas) > 0
                    ):
                        lr_scheduler.lr_lambdas.append(lr_scheduler.lr_lambdas[0])
                        logger.info(
                            "Patched lr_scheduler state to track the newly unfrozen backbone parameters."
                        )

            self.unfrozen = True


class FocalLossTrainer(Trainer):
    """HuggingFace Trainer subclass that uses FocalLoss instead of CrossEntropyLoss."""

    def __init__(self, focal_alpha=0.6, focal_gamma=2.0, **kwargs):
        super().__init__(**kwargs)
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.focal_loss_fn = FocalLoss(
            alpha=focal_alpha, gamma=focal_gamma, label_smoothing=0.05
        )
        logger.info(
            f"FocalLossTrainer active: alpha={focal_alpha}, gamma={focal_gamma}"
        )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        sample_weight = inputs.pop("sample_weight", None)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if labels.dim() == 2:
            log_probs = F.log_softmax(logits, dim=-1)
            loss = -(labels * log_probs).sum(dim=-1).mean()
        elif sample_weight is not None:
            per = FocalLoss(alpha=self.focal_alpha, gamma=self.focal_gamma,
                            reduction="none", label_smoothing=0.05)(logits, labels)
            loss = (per * sample_weight.to(dtype=per.dtype, device=per.device)).mean()
        else:
            loss = self.focal_loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


class MixupTrainer(Trainer):
    """HuggingFace Trainer that handles soft labels from Mixup using soft cross-entropy."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if labels.dim() == 2:
            log_probs = F.log_softmax(logits, dim=-1)
            loss = -(labels * log_probs).sum(dim=-1).mean()
        else:
            loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
        return (loss, outputs) if return_outputs else loss


class WeightedCETrainer(Trainer):
    """Trainer for the quality-aware ablation."""

    def __init__(self, label_smoothing=0.05, **kwargs):
        super().__init__(**kwargs)
        self.label_smoothing = label_smoothing

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        sample_weight = inputs.pop("sample_weight", None)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if sample_weight is None:
            loss = F.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)
        else:
            per = F.cross_entropy(
                logits, labels, label_smoothing=self.label_smoothing, reduction="none"
            )
            sw = sample_weight.to(dtype=per.dtype, device=per.device)
            loss = (per * sw).mean()
        return (loss, outputs) if return_outputs else loss


def run_zero_shot_audioset_baseline(args, exp, pipeline_output_dir=None):
    """Zero-shot baseline: score each recording with the pretrained AudioSet 'Heart murmur' class, without fine-tuning."""
    import torch
    import sqlite3
    import mlflow
    from torch.utils.data import DataLoader
    from transformers import ASTForAudioClassification

    logger.info(f"Starting zero-shot (no fine-tuning) AudioSet baseline: {exp['name']}")

    base_dir = (
        pipeline_output_dir
        if pipeline_output_dir
        else (args.output_dir if hasattr(args, "output_dir") else "checkpoints")
    )
    output_dir = os.path.join(base_dir, exp["name"])
    os.makedirs(output_dir, exist_ok=True)

    if getattr(args, "mlflow_tracking_uri", None):
        mlflow.set_tracking_uri(args.mlflow_tracking_uri)
    mlflow.set_experiment(getattr(args, "mlflow_experiment", "unified_prod_experiment"))

    set_seed(getattr(args, "seed", 42))

    model_name = getattr(args, "model_name", "MIT/ast-finetuned-audioset-10-10-0.4593")
    sample_rate = getattr(args, "sample_rate", 16000)
    max_length = getattr(args, "max_length", 1024)
    batch_size = getattr(args, "batch_size", 16)
    calibrated_score_lambda = getattr(args, "calibrated_score_lambda", 0.20)

    data_root = (
        os.path.dirname(args.db_path)
        if getattr(args, "db_path", None) and os.path.exists(args.db_path)
        else "/kaggle/input/mumurdetection"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        logger.warning("GPU is required for this script.")

    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = ASTForAudioClassification.from_pretrained(model_name)
    model.to(device)
    model.eval()

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    murmur_idx = next(
        (k for k, v in id2label.items() if v.strip().lower() == "heart murmur"), None
    )
    heartbeat_idx = next(
        (
            k
            for k, v in id2label.items()
            if v.strip().lower() == "heart sounds, heartbeat"
        ),
        None,
    )
    if murmur_idx is None:
        raise RuntimeError(
            f"'Heart murmur' label not found among {len(id2label)} classes in "
            f"{model_name}'s id2label map."
        )
    logger.info(
        "[zero-shot] Using AudioSet class index {} ('Heart murmur') of {} "
        "total classes as the murmur score.{}",
        murmur_idx,
        len(id2label),
        (
            f" Index {heartbeat_idx} ('Heart sounds, heartbeat') is also logged."
            if heartbeat_idx is not None
            else ""
        ),
    )

    use_standard_preprocessing = exp.get("cfg", {}).get(
        "use_standard_preprocessing", False
    )
    if use_standard_preprocessing:
        feature_cfg = FeatureConfig(
            sample_rate=sample_rate,
            normalize=not getattr(args, "no_normalize", False),
            remove_dc=not getattr(args, "no_remove_dc", False),
            pre_emphasis=getattr(args, "pre_emphasis", 0.97),
            bandpass_low=getattr(args, "bandpass_low", 20.0),
            bandpass_high=getattr(args, "bandpass_high", 1200.0),
            rms_normalize=not getattr(args, "no_rms_normalize", False),
            rms_target=getattr(args, "rms_target", 0.1),
            trim_silence=not getattr(args, "no_trim_silence", False),
            trim_db=getattr(args, "trim_db", -40.0),
            max_duration_seconds=getattr(args, "max_duration_seconds", 10.0),
            is_train=False,
        )
        collator = DataCollatorAST(
            feature_extractor=feature_extractor,
            data_root=data_root,
            cfg=feature_cfg,
            max_length=max_length,
            seed=getattr(args, "seed", 42),
        )
    else:
        collator = DataCollatorASTRaw(
            feature_extractor, data_root, sample_rate=sample_rate, max_length=max_length
        )

    @torch.no_grad()
    def score_hf_dataset(hf_dataset):
        """Return two-column logits [0, murmur logit] in the row order of hf_dataset."""
        if len(hf_dataset) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        loader = DataLoader(
            hf_dataset,
            batch_size=batch_size,
            collate_fn=collator,
            shuffle=False,
        )
        murmur_logit_chunks = []
        for batch in loader:
            input_values = batch["input_values"].to(device)
            outputs = model(input_values=input_values)
            murmur_logit_chunks.append(
                outputs.logits[:, murmur_idx].detach().cpu().numpy()
            )
        murmur_logits = np.concatenate(murmur_logit_chunks)
        return np.stack([np.zeros_like(murmur_logits), murmur_logits], axis=-1).astype(
            np.float32
        )

    zs_temperature_scaling = False  # reported scores are never temperature-fitted on any cohort
    results = {"status": "SUCCESS", "final_eval_temperature_scaling": zs_temperature_scaling}
    if mlflow.active_run() is not None:
        mlflow.end_run()
    mlflow.start_run(run_name=exp["name"])
    try:
        train_records, val_records = build_records(
            args.db_path if getattr(args, "db_path", None) and os.path.exists(args.db_path) else data_root
        )
        _, val_dataset, val_rel_paths = build_datasets(train_records, val_records)
        pseudo_logits = score_hf_dataset(val_dataset)
        physio_metrics = compute_patient_metrics(
            logits=pseudo_logits,
            labels=np.array([r[1] for r in val_records]),
            rel_paths=val_rel_paths,
            val_records=val_records,
            apply_temperature_scaling=zs_temperature_scaling,
            temperature_min=getattr(args, "temperature_min", 0.8),
            temperature_max=getattr(args, "temperature_max", 3.0),
            temperature_steps=getattr(args, "temperature_steps", 25),
        )
        cal_score = float(
            physio_metrics.get("auc_pr", 0)
        ) - calibrated_score_lambda * float(physio_metrics.get("brier", 0))
        mlflow.log_metric("final_eval_auc_pr", float(physio_metrics.get("auc_pr", 0)))
        mlflow.log_metric("final_eval_brier", float(physio_metrics.get("brier", 0)))
        mlflow.log_metric("final_eval_calibrated_score", cal_score)
        mlflow.log_metric(
            "final_eval_temperature", float(physio_metrics.get("temperature", 1.0))
        )

        results["best_cal_score"] = cal_score
        results["physionet22_val"] = {
            "auc": physio_metrics.get("auc_roc", 0),
            "auc_ci": [
                physio_metrics.get("auc_roc_ci_low", 0),
                physio_metrics.get("auc_roc_ci_high", 0),
            ],
            "auc_pr": physio_metrics.get("auc_pr", 0),
            "brier": physio_metrics.get("brier", 0),
            "cal_score": cal_score,
            "sens": physio_metrics.get("sensitivity", 0),
            "spec": physio_metrics.get("specificity", 0),
            "acc": physio_metrics.get("accuracy", 0),
            "mcc": physio_metrics.get("mcc", 0),
        }

        logger.info(
            "[zero-shot] Starting external scoring on OHH-2025"
        )
        cohorts = ["OHH-2025"]
        db_path = (
            args.db_path
            if getattr(args, "db_path", None) and os.path.exists(args.db_path)
            else (_locate_db(data_root) or "")
        )

        if os.path.exists(db_path):
            conn = sqlite3.connect(db_path, uri=True)
            c = conn.cursor()
            for cohort in cohorts:
                try:
                    cohort_records, cohort_val_records = [], []
                    use_db = True
                    if cohort == "OHH-2025":
                        if getattr(args, "ohh_folder", None) and os.path.exists(
                            args.ohh_folder
                        ):
                            full_ohh_dir = args.ohh_folder
                        else:
                            full_ohh_dir = os.path.join(
                                data_root,
                                "ohh_2025_dataset",
                                "onehearthealth_2025_per_patient",
                            )
                        if os.path.exists(full_ohh_dir):
                            use_db = (
                                False
                            )
                            for label_str, label_val in [
                                ("Abnormal", 1),
                                ("Normal", 0),
                            ]:
                                d_path = os.path.join(full_ohh_dir, label_str)
                                if not os.path.exists(d_path):
                                    continue
                                for patient_id in os.listdir(d_path):
                                    p_path = os.path.join(d_path, patient_id)
                                    if not os.path.isdir(p_path):
                                        continue
                                    for f in os.listdir(p_path):
                                        if f.endswith(".wav"):
                                            abs_path = os.path.join(p_path, f)
                                            cohort_records.append((abs_path, label_val))
                                            cohort_val_records.append(
                                                (abs_path, label_val, patient_id)
                                            )
                        else:
                            logger.warning(
                                "OHH-2025 folder not found at {}; falling back to the "
                                "SQLite DB copy (same audio - original WAV bytes "
                                "stored losslessly via zstd, scoped to "
                                "project_name='OHH-2025').",
                                full_ohh_dir,
                            )

                    if use_db:
                        c.execute(
                            "SELECT a.uuid, a.patient_id, a.has_murmur, b.audio_file "
                            "FROM audio_info a JOIN audio_raw_zstd b ON a.uuid = b.uuid "
                            "WHERE a.project_name = ? COLLATE NOCASE",
                            (cohort,),
                        )
                        for row in c.fetchall():
                            uuid_str, patient_id, label, audio_zstd = row
                            cohort_records.append((uuid_str, label, audio_zstd))
                            cohort_val_records.append(
                                (uuid_str, label, patient_id, audio_zstd)
                            )

                    if not cohort_records:
                        continue

                    cohort_dataset = FeatureDataset(cohort_records).to_hf_dataset()
                    cohort_pseudo_logits = score_hf_dataset(cohort_dataset)
                    cohort_metrics = compute_patient_metrics(
                        logits=cohort_pseudo_logits,
                        labels=np.array([r[1] for r in cohort_records]),
                        rel_paths=[r[0] for r in cohort_records],
                        val_records=cohort_val_records,
                        apply_temperature_scaling=False,  # external cohorts are scored blind (T = 1)
                        temperature_min=getattr(args, "temperature_min", 0.8),
                        temperature_max=getattr(args, "temperature_max", 3.0),
                        temperature_steps=getattr(args, "temperature_steps", 25),
                    )
                    n_patients = len(set(r[2] for r in cohort_val_records))
                    results[cohort] = {
                        "auc": cohort_metrics.get("auc_roc", "-"),
                        "auc_ci": [
                            cohort_metrics.get("auc_roc_ci_low", 0),
                            cohort_metrics.get("auc_roc_ci_high", 0),
                        ],
                        "n_patients": n_patients,
                    }
                except Exception as cohort_err:
                    logger.warning(
                        "[zero-shot] Cohort {} failed, skipping: {}",
                        cohort,
                        cohort_err,
                    )
                    results[f"{cohort}_error"] = str(cohort_err)
            conn.close()
    finally:
        mlflow.end_run()

    return results


def run_prod_pipeline_experiment(
    args, exp, resume_dir, noise_splits, pipeline_output_dir=None
):
    import optuna
    import mlflow
    import torch
    import sqlite3
    from transformers import ASTForAudioClassification

    logger.info(f"Starting PROD AST murmur fine-tuning for experiment: {exp['name']}")

    base_dir = (
        pipeline_output_dir
        if pipeline_output_dir
        else (args.output_dir if hasattr(args, "output_dir") else "checkpoints")
    )
    output_dir = os.path.join(base_dir, exp["name"])
    os.makedirs(output_dir, exist_ok=True)

    if getattr(args, "mlflow_tracking_uri", None):
        mlflow.set_tracking_uri(args.mlflow_tracking_uri)
    mlflow.set_experiment(getattr(args, "mlflow_experiment", "unified_prod_experiment"))
    if mlflow.active_run() is not None:
        mlflow.end_run()

    if not torch.cuda.is_available():
        logger.warning("GPU is required for this script.")

    set_seed(getattr(args, "seed", 42))

    cfg = exp.get("cfg", {})

    use_focal = exp.get("focal", False)
    focal_alpha = exp.get("fa", 0.6)
    focal_gamma = exp.get("fg", 2.0)
    active_augs = [k for k, v in cfg.items() if v and k.startswith("use_")]
    noise_lambda = cfg.get("lambda_val", None)
    print(f"\nConfiguration of {exp['name']}")
    print(
        f"    Focal Loss:    {use_focal}"
        + (f" (alpha={focal_alpha}, gamma={focal_gamma})" if use_focal else "")
    )
    print(f"    Augmentations: {active_augs if active_augs else 'None (baseline)'}")
    print(f"    Noise Lambda:  {noise_lambda}")
    print(f"    Unfreeze:      {exp.get('unfreeze', False)}")
    print(
        f"    Noise Files:   {len(noise_splits.get('train', []))} available", flush=True
    )

    feature_cfg = FeatureConfig(
        sample_rate=getattr(args, "sample_rate", 16000),
        normalize=not getattr(args, "no_normalize", False),
        remove_dc=not getattr(args, "no_remove_dc", False),
        pre_emphasis=getattr(args, "pre_emphasis", 0.97),
        bandpass_low=getattr(args, "bandpass_low", 20.0),
        bandpass_high=getattr(args, "bandpass_high", 1200.0),
        rms_normalize=not getattr(args, "no_rms_normalize", False),
        rms_target=getattr(args, "rms_target", 0.1),
        trim_silence=not getattr(args, "no_trim_silence", False),
        trim_db=getattr(args, "trim_db", -40.0),
        max_duration_seconds=getattr(args, "max_duration_seconds", 10.0),
        use_spec_augment=cfg.get("use_spec_augment", False),
        spec_freq_mask=cfg.get("spec_freq_mask", 12),
        spec_time_mask=cfg.get("spec_time_mask", 48),
        spec_cardiac_constrained=cfg.get("spec_cardiac_constrained", False),
        use_lung_noise=cfg.get("use_lung_noise", False),
        use_polarity_flip=cfg.get("use_polarity_flip", False),
        use_gain_jitter=cfg.get("use_gain_jitter", False),
        gain_jitter_range=cfg.get("gain_jitter_range", 0.3),
        use_hpss_eq=cfg.get("use_hpss_eq", False),
        use_mixup=cfg.get("use_mixup", False),
        mixup_alpha=cfg.get("mixup_alpha", 0.4),
        use_cardiac_crop=cfg.get("use_cardiac_crop", False),
        use_resp_am=cfg.get("use_resp_am", False),
        resp_am_depth=cfg.get("resp_am_depth", 0.3),
        use_quality_weight=cfg.get("use_quality_weight", False),
        quality_weight_min=cfg.get("quality_weight_min", 0.5),
        lambda_val=cfg.get("lambda_val", None),
        noise_files=noise_splits.get("train", []),
        is_train=True,
    )

    data_root = (
        os.path.dirname(args.db_path)
        if getattr(args, "db_path", None) and os.path.exists(args.db_path)
        else "/kaggle/input/mumurdetection"
    )
    config = TrainConfig(
        data_root=data_root,
        output_dir=output_dir,
        model_name=getattr(
            args, "model_name", "MIT/ast-finetuned-audioset-10-10-0.4593"
        ),
        seed=getattr(args, "seed", 42),
        max_trials=getattr(args, "max_trials", 1),
        patience_trials=getattr(args, "patience_trials", 3),
        epochs=args.epochs,
        feature_cfg=feature_cfg,
        max_length=getattr(args, "max_length", 1024),
        ohh_folder=getattr(args, "ohh_folder", None),
    )

    train_records, val_records = build_records(
        args.db_path if getattr(args, "db_path", None) and os.path.exists(args.db_path) else config.data_root
    )
    train_dataset, val_dataset, val_rel_paths = build_datasets(
        train_records, val_records
    )

    feature_extractor = AutoFeatureExtractor.from_pretrained(config.model_name)

    training_temperature_scaling = not getattr(args, "disable_temperature_scaling", False)
    final_temperature_scaling = False  # final reporting is always T = 1; no temperature is fitted on an external cohort
    _eval_phase = {"final": False}

    def compute_metrics_fn(eval_pred):
        logits = eval_pred.predictions
        labels = eval_pred.label_ids
        return compute_patient_metrics(
            logits=logits,
            labels=labels,
            rel_paths=val_rel_paths,
            val_records=val_records,
            apply_temperature_scaling=(
                final_temperature_scaling if _eval_phase["final"] else training_temperature_scaling
            ),
            temperature_min=getattr(args, "temperature_min", 0.8),
            temperature_max=getattr(args, "temperature_max", 3.0),
            temperature_steps=getattr(args, "temperature_steps", 25),
        )

    def model_init(trial: Optional[optuna.Trial] = None):
        label2id = {"Normal": 0, "Abnormal": 1}
        id2label = {0: "Normal", 1: "Abnormal"}
        model = ASTForAudioClassification.from_pretrained(
            config.model_name,
            num_labels=2,
            label2id=label2id,
            id2label=id2label,
            ignore_mismatched_sizes=True,
        )
        freeze_base = not exp.get("unfreeze", False)
        if exp.get("progressive_unfreeze", False):
            freeze_base = True

        if freeze_base:
            base = getattr(model, "audio_spectrogram_transformer", None)
            if base is not None:
                for param in base.parameters():
                    param.requires_grad = False
        return model

    num_train_samples = len(train_dataset)
    batches_per_epoch = max(1, num_train_samples // args.batch_size)
    eval_steps = max(1, batches_per_epoch // 5)

    training_args = TrainingArguments(
        output_dir=config.output_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        label_smoothing_factor=getattr(args, "label_smoothing", 0.05),
        logging_steps=eval_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_auc_pr",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        report_to=["mlflow"],
        remove_unused_columns=False,
        save_total_limit=1,
        save_only_model=True,
    )

    metrics_csv_path = os.path.join(config.output_dir, "metrics_checkpoints.csv")

    trainer_common_kwargs = dict(
        model_init=model_init,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorAST(
            feature_extractor=feature_extractor,
            data_root=config.data_root,
            cfg=config.feature_cfg,
            max_length=config.max_length,
            seed=getattr(args, "seed", 42),
        ),
        compute_metrics=compute_metrics_fn,
        callbacks=[
            OptunaMLflowRunCallback(getattr(args, "optuna_study_name", "prod_study")),
            MetricsCheckpointCallback(
                metrics_csv_path,
                calibrated_score_lambda=getattr(args, "calibrated_score_lambda", 0.20),
            ),
            EarlyStoppingCallback(
                early_stopping_patience=getattr(args, "early_stopping_patience", 2)
            ),
        ],
    )

    if exp.get("progressive_unfreeze", False):
        trainer_common_kwargs["callbacks"].append(
            ProgressiveUnfreezeCallback(unfreeze_epoch=3)
        )

    use_mixup = cfg.get("use_mixup", False)
    use_quality_weight = cfg.get("use_quality_weight", False)

    if use_focal:
        trainer = FocalLossTrainer(
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma,
            **trainer_common_kwargs,
        )
    elif use_mixup:
        trainer = MixupTrainer(**trainer_common_kwargs)
    elif use_quality_weight:
        trainer = WeightedCETrainer(**trainer_common_kwargs)
    else:
        trainer = Trainer(**trainer_common_kwargs)

    if config.max_trials > 1:
        logger.info("Starting Optuna hyperparameter search with Trainer")

        def compute_objective(metrics: Dict[str, float]) -> float:
            return float(metrics.get("eval_auc_pr", 0.0))

        def hp_space(trial: optuna.Trial) -> Dict[str, float | int | bool]:
            return {
                "learning_rate": trial.suggest_float(
                    "learning_rate", 1e-5, 5e-4, log=True
                ),
                "per_device_train_batch_size": trial.suggest_categorical(
                    "per_device_train_batch_size", [16, 64, 128]
                ),
                "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
                "num_train_epochs": trial.suggest_categorical(
                    "num_train_epochs", [1, 5, 10]
                ),
            }

        best_run = trainer.hyperparameter_search(
            direction="maximize",
            backend="optuna",
            n_trials=config.max_trials,
            hp_space=hp_space,
            compute_objective=compute_objective,
            study_name=getattr(args, "optuna_study_name", "prod_study"),
            storage=getattr(args, "optuna_storage", "sqlite:///optuna.db"),
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=getattr(args, "optuna_seed", 42)),
        )
        return {"status": "SUCCESS", "best_objective": best_run.objective}

    trainer.train()
    _eval_phase["final"] = True
    metrics = trainer.evaluate()

    eval_auc_pr = metrics.get("eval_auc_pr")
    eval_brier = metrics.get("eval_brier")
    eval_temperature = metrics.get("eval_temperature")
    if eval_auc_pr is not None and eval_brier is not None:
        final_calibrated_score = float(eval_auc_pr) - getattr(
            args, "calibrated_score_lambda", 0.20
        ) * float(eval_brier)
        mlflow.log_metric("final_eval_auc_pr", float(eval_auc_pr))
        mlflow.log_metric("final_eval_brier", float(eval_brier))
        mlflow.log_metric("final_eval_calibrated_score", final_calibrated_score)
    if eval_temperature is not None:
        mlflow.log_metric("final_eval_temperature", float(eval_temperature))

    logger.info("Starting blind external analysis on OHH-2025")
    cohorts = ["OHH-2025"]
    db_path = (
        args.db_path
        if getattr(args, "db_path", None) and os.path.exists(args.db_path)
        else (_locate_db(config.data_root) or "")
    )
    results = {
        "status": "SUCCESS",
        "best_cal_score": metrics.get("eval_calibrated_score", 0),
        "final_eval_temperature_scaling": final_temperature_scaling,
    }

    results["physionet22_val"] = {
        "auc": metrics.get("eval_auc_roc", 0),
        "auc_ci": [
            metrics.get("eval_auc_roc_ci_low", 0),
            metrics.get("eval_auc_roc_ci_high", 0),
        ],
        "auc_pr": metrics.get("eval_auc_pr", 0),
        "brier": metrics.get("eval_brier", 0),
        "cal_score": metrics.get("eval_calibrated_score", 0),
        "sens": metrics.get("eval_sensitivity", 0),
        "spec": metrics.get("eval_specificity", 0),
        "acc": metrics.get("eval_accuracy", 0),
        "mcc": metrics.get("eval_mcc", 0),
    }

    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path, uri=True)
        c = conn.cursor()
        for cohort in cohorts:
            cohort_records, cohort_val_records = [], []
            use_db = True
            if cohort == "OHH-2025":
                if getattr(config, "ohh_folder", None) and os.path.exists(
                    config.ohh_folder
                ):
                    full_ohh_dir = config.ohh_folder
                else:
                    full_ohh_dir = os.path.join(
                        config.data_root,
                        "ohh_2025_dataset",
                        "onehearthealth_2025_per_patient",
                    )
                if os.path.exists(full_ohh_dir):
                    use_db = False
                    for label_str, label_val in [("Abnormal", 1), ("Normal", 0)]:
                        d_path = os.path.join(full_ohh_dir, label_str)
                        if not os.path.exists(d_path):
                            continue
                        for patient_id in os.listdir(d_path):
                            p_path = os.path.join(d_path, patient_id)
                            if not os.path.isdir(p_path):
                                continue
                            for f in os.listdir(p_path):
                                if f.endswith(".wav"):
                                    abs_path = os.path.join(p_path, f)
                                    cohort_records.append((abs_path, label_val))
                                    cohort_val_records.append(
                                        (abs_path, label_val, patient_id)
                                    )
                else:
                    logger.warning(
                        "OHH-2025 folder not found at {}; falling back to the "
                        "SQLite DB copy (same audio - original WAV bytes stored "
                        "losslessly via zstd, scoped to project_name='OHH-2025').",
                        full_ohh_dir,
                    )

            if use_db:
                c.execute(
                    "SELECT a.uuid, a.patient_id, a.has_murmur, b.audio_file FROM audio_info a JOIN audio_raw_zstd b ON a.uuid = b.uuid WHERE a.project_name = ? COLLATE NOCASE",
                    (cohort,),
                )
                for row in c.fetchall():
                    uuid_str, patient_id, label, audio_zstd = row
                    cohort_records.append((uuid_str, label, audio_zstd))
                    cohort_val_records.append((uuid_str, label, patient_id, audio_zstd))

            if cohort_records:
                cohort_dataset = FeatureDataset(cohort_records).to_hf_dataset()
                preds = trainer.predict(cohort_dataset)
                cohort_metrics = compute_patient_metrics(
                    logits=preds.predictions,
                    labels=preds.label_ids,
                    rel_paths=[r[0] for r in cohort_records],
                    val_records=cohort_val_records,
                    apply_temperature_scaling=False,  # external cohorts are scored blind (T = 1)
                    temperature_min=getattr(args, "temperature_min", 0.8),
                    temperature_max=getattr(args, "temperature_max", 3.0),
                    temperature_steps=getattr(args, "temperature_steps", 25),
                )
                n_patients = len(set(r[2] for r in cohort_val_records))
                results[cohort] = {
                    "auc": cohort_metrics.get("auc_roc", "-"),
                    "auc_ci": [
                        cohort_metrics.get("auc_roc_ci_low", 0),
                        cohort_metrics.get("auc_roc_ci_high", 0),
                    ],
                    "n_patients": n_patients,
                }
        conn.close()
    if not getattr(args, "skip_model_save", False):
        trainer.save_model(os.path.join(config.output_dir, "best_model"))
    for checkpoint in glob.glob(os.path.join(config.output_dir, "checkpoint-*")):
        shutil.rmtree(checkpoint, ignore_errors=True)
    if mlflow.active_run() is not None:
        mlflow.end_run()
    return results


CHALLENGE_ENTRIES = {
    "CUEDAcoustics": {
        "zip": "CUEDAcoustics_Murmur_Outcome.zip",
        "root": "physionet-challenge-2022",
        "sha256": "063f697c2efb7e362ccd8709a8e9dfdca6ef7c122a1cb29c9dee814ba4fefa8f",
        "pip": [("catboost", "catboost==1.2.10"), ("Cython", "cython==3.3.1")],
    },
    "HearTech": {
        "zip": "HearTech_Murmur_Outcome.zip",
        "root": "CinC2022_Submission",
        "sha256": "33c5674d80af6abc992a1cabbc93c0b6dea0d73cfe38e69876d9c61bd4d4f7ac",
        "pip": [],
    },
}


CHALLENGE_PATCHES = {
    "CUEDAcoustics": [
        ("team_code.py", "pred_df = pred_df.groupby(level=[0, 1]).mean()",
         "pred_df = pred_df.groupby(level=[0, 1]).mean(numeric_only=True)", 1,
         "pandas>=2 no longer drops the text column (murmur timing) silently, as the entry's pandas 1.4 did"),
        ("src/neural_networks.py", 'torch.load(pathlib.Path(model_folder) / f"model_{fold}.pt")',
         'torch.load(pathlib.Path(model_folder) / f"model_{fold}.pt", map_location="cpu")', 1,
         "load on CPU; the runner moves the network to the device"),
    ],
    "HearTech": [
        ("team_code.py", "min_lr=1e-7, verbose=verbose)", "min_lr=1e-7)", 2,
         "ReduceLROnPlateau lost its print-only `verbose` argument in torch 2.x"),
        ("team_code.py", "    # Stage 2: Train the classifier for Outcome classification\n",
         "    return  # comparison run: stop after the murmur classifier (stage 2 trains the separate outcome model)\n"
         "    # Stage 2: Train the classifier for Outcome classification\n", 1,
         "the outcome classifier is trained after, and independently of, the murmur classifier"),
    ],
}

CHALLENGE_SMOKE_PATCHES = {
    "CUEDAcoustics": [("src/neural_networks.py", "TRAINING_MAX_EPOCHS = 1000", "TRAINING_MAX_EPOCHS = 3", 1, "smoke")],
    "HearTech": [("config.py", "'epochs': 100,", "'epochs': 1,", 1, "smoke")],
}


_CHALLENGE_MODULE_NAMES = {
    "team_code", "helper_code", "utils", "src", "viterbi_hmm", "HMSSNet", "config", "data", "loss",
    "evaluate_model",
}
OHH_LOCATIONS = ("APEX", "LLSB", "MLSB", "ULSB", "URSB")


CHALLENGE_STRIP_EDGE_ZEROS = {"CUEDAcoustics", "HearTech"}


def _challenge_search_roots(args):
    """Folders searched for the entry archives and the CirCor labels (--challenge_dir, then Kaggle inputs)."""
    roots = [getattr(args, "challenge_dir", None), "/kaggle/input"]
    return [os.path.abspath(r) for r in roots if r and os.path.isdir(r)]


def _find_path(roots, predicate, want_dir=False):
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            for name in (dirnames if want_dir else filenames):
                p = os.path.join(dirpath, name)
                if predicate(p):
                    return p
    return None


def _sha256(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _challenge_source(entry, roots, work_dir, smoke):
    """Unpack the entry's archived source, verify it, apply CHALLENGE_PATCHES; returns the code folder."""
    import zipfile, urllib.request

    spec = CHALLENGE_ENTRIES[entry]

    zpath = _find_path(roots, lambda p: os.path.basename(p) in (spec["zip"], spec["zip"] + ".bin"))
    if zpath is None:
        zpath = os.path.join(work_dir, spec["zip"])
        url = f"https://physionet.org/files/challenge-2022/1.0.0/sources/{spec['zip']}"
        logger.info("Challenge entry: {} not attached; downloading {}", spec["zip"], url)
        import shutil
        import ssl

        try:
            import certifi

            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        with urllib.request.urlopen(url, timeout=120, context=ctx) as resp, open(zpath, "wb") as fh:
            shutil.copyfileobj(resp, fh)
    digest = _sha256(zpath)
    if digest != spec["sha256"]:
        raise RuntimeError(f"{spec['zip']}: SHA-256 {digest} does not match the PhysioNet archive ({spec['sha256']})")
    out = os.path.join(work_dir, f"{entry}_src")
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(out)
    code = _find_path([out], lambda p: os.path.basename(p) == spec["root"], want_dir=True)
    if code is None:
        raise RuntimeError(f"{spec['zip']}: folder {spec['root']} not found in the archive")
    applied = []
    for rel, old, new, count, reason in CHALLENGE_PATCHES[entry] + (CHALLENGE_SMOKE_PATCHES[entry] if smoke else []):
        p = os.path.join(code, rel)
        with open(p, encoding="utf-8") as fh:
            text = fh.read()
        if text.count(old) != count:
            raise RuntimeError(f"{entry} patch for {rel} expected {count} match(es) of {old!r}, found {text.count(old)}")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(text.replace(old, new))
        applied.append({"file": rel, "old": old, "new": new, "matches": count, "reason": reason})
    return code, applied, digest


def _ensure_pip(pairs):
    import importlib.util

    missing = [pip for mod, pip in pairs if importlib.util.find_spec(mod) is None]
    if missing:
        logger.info("Challenge entry: pip install {}", missing)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _circor_labels_dir(roots):
    """Folder with the official CirCor v1.0.3 .txt/.tsv files (Kaggle dataset someshbsaini/circor-labels-v1-0-3)."""
    hit = _find_path(roots, lambda p: os.path.basename(p) == "2530.txt" and os.path.exists(
        os.path.join(os.path.dirname(p), "2530_AV.tsv")))
    if hit is None:
        raise FileNotFoundError("CirCor v1.0.3 annotations not found. Pass their parent directory to --challenge_dir.")
    return os.path.dirname(hit)


def _verify_labels(labels_dir, names):
    """Checks every label file used against PhysioNet's SHA-256 list shipped with the labels."""
    sums_path = None
    for cand in (os.path.join(labels_dir, "SHA256SUMS.txt"), os.path.join(os.path.dirname(labels_dir), "SHA256SUMS.txt"),
                 os.path.join(labels_dir, "SHA256SUMS_labels.txt")):
        if os.path.exists(cand):
            sums_path = cand
            break
    if sums_path is None:
        raise FileNotFoundError(f"no SHA256SUMS next to {labels_dir}")
    sums = {}
    for line in open(sums_path):
        parts = line.split()
        if len(parts) == 2:
            sums[os.path.basename(parts[1])] = parts[0]
    bad = [n for n in names if sums.get(n) != _sha256(os.path.join(labels_dir, n))]
    if bad:
        raise RuntimeError(f"{len(bad)} CirCor label files fail the PhysioNet checksum, e.g. {bad[:3]}")


def _smoke_subset(train_records, db_path, labels_dir):
    """--challenge_smoke only: 15 Present, 5 Unknown and 25 Absent training patients, to exercise the code fast."""
    conn = sqlite3.connect(db_path, uri=True)
    pid_of = dict(conn.execute("SELECT uuid, patient_id FROM audio_info WHERE project_name = 'physionet22' COLLATE NOCASE"))
    conn.close()
    status = {}
    for pid in sorted({str(pid_of[r[0]]) for r in train_records}):
        for line in open(os.path.join(labels_dir, f"{pid}.txt")):
            if line.startswith("#Murmur:"):
                status[pid] = line.split(": ")[1].strip()
    keep = set()
    for cls, n in (("Present", 15), ("Unknown", 5), ("Absent", 25)):
        keep |= set([p for p, c in status.items() if c == cls][:n])
    return [r for r in train_records if str(pid_of[r[0]]) in keep]


def _build_circor_training_folder(db_path, train_records, labels_dir, out_dir):
    """PhysioNet-format training_data folder for the AST's CirCor training patients: the DB audio (original WAV bytes) plus the official .txt/.tsv files."""
    import shutil

    os.makedirs(out_dir, exist_ok=True)
    conn = sqlite3.connect(db_path, uri=True)
    meta = {u: (pid, name) for u, pid, name in conn.execute(
        "SELECT uuid, patient_id, audio_file_name FROM audio_info WHERE project_name = 'physionet22' COLLATE NOCASE")}
    conn.close()
    dctx = zstd.ZstdDecompressor()
    patients, written = set(), set()
    for uuid_str, _label, audio_zstd in train_records:
        pid, name = meta[uuid_str]
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(dctx.decompress(audio_zstd))
        written.add(name)
        patients.add(str(pid))
    names = []
    for pid in sorted(patients):
        header = os.path.join(labels_dir, f"{pid}.txt")
        names.append(f"{pid}.txt")
        lines = open(header).read().split("\n")
        n_loc = int(lines[0].split(" ")[1])
        for line in lines[1 : n_loc + 1]:
            wav, tsv = line.split(" ")[2], line.split(" ")[3]
            if wav not in written:
                raise RuntimeError(f"patient {pid}: {wav} is listed in the header but missing from the DB split")
            names.append(tsv)
    _verify_labels(labels_dir, names)
    for n in names:
        shutil.copy(os.path.join(labels_dir, n), os.path.join(out_dir, n))
    return len(patients), len(written)


def _strip_edge_zeros(x):
    """Removes leading/trailing runs of exact digital zeros (present at the start of many OHH-2025 files, far more often in murmur than in normal recordings)."""
    nz = np.flatnonzero(x)
    return x[nz[0] : nz[-1] + 1] if nz.size else x[:0]


def _int16_at_4k(src):
    """Decode a zstd-compressed DB WAV blob or a WAV path to int16 at 4 kHz, the form the entries' own loaders produce (scipy.io.wavfile on 4 kHz CirCor files)."""
    import io

    import soundfile as sf

    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(zstd.ZstdDecompressor().decompress(src))
    data, sr = sf.read(src, dtype="int16", always_2d=True)
    x = data[:, 0] if data.shape[1] == 1 else data.mean(axis=1).astype(np.int16)
    if sr != 4000:
        y = torchaudio.functional.resample(torch.from_numpy(x.astype(np.float32) / 32768.0)[None], sr, 4000)[0].numpy()
        x = np.clip(np.round(y * 32768.0), -32768, 32767).astype(np.int16)
    return x


def _patient_auc_with_ci(y_true, y_score, bootstrap_samples=BOOTSTRAP_SAMPLES, ci=BOOTSTRAP_CI, seed=BOOTSTRAP_SEED):
    """Patient-level AUROC with the same bootstrap as compute_patient_metrics (same RNG, draws and quantiles)."""
    y_true, y_score = list(y_true), list(y_score)
    auc = float(roc_auc_score(y_true, y_score)) if len(set(y_true)) > 1 else 0.0
    rng = np.random.default_rng(seed)
    indices = np.arange(len(y_true))
    vals = []
    for _ in range(bootstrap_samples):
        idx = rng.choice(indices, size=len(indices), replace=True)
        y_t = [y_true[i] for i in idx]
        y_s = [y_score[i] for i in idx]
        vals.append(float(roc_auc_score(y_t, y_s)) if len(set(y_t)) > 1 else 0.0)
    alpha = (1.0 - ci) / 2.0
    return auc, [float(np.quantile(vals, alpha)), float(np.quantile(vals, 1.0 - alpha))]


class _ChallengeModules:
    """Imports an entry's modules from its code folder and removes them (and restores anything they shadowed) afterwards, so two entries can run in one process."""

    def __init__(self, code_dir):
        self.code_dir = code_dir

    def __enter__(self):
        self.saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in _CHALLENGE_MODULE_NAMES}
        for k in self.saved:
            del sys.modules[k]
        sys.path.insert(0, self.code_dir)
        self.cwd = os.getcwd()
        os.chdir(self.code_dir)
        return self

    def __exit__(self, *exc):
        os.chdir(self.cwd)
        sys.path.remove(self.code_dir)
        for k in [k for k, m in sys.modules.items() if (getattr(m, "__file__", None) or "").startswith(self.code_dir)]:
            del sys.modules[k]
        sys.modules.update(self.saved)
        return False


_CUED_EXCLUDED = []


def _score_cued(nn_mod, seg_mod, model, recordings, gpu):
    """CUED_Acoustics run_challenge_model, murmur part."""
    from collections import defaultdict

    location_predictions = defaultdict(list)
    for recording, name in recordings:
        features, _fs = nn_mod.calculate_features(torch.as_tensor(recording.copy()), 4000)
        if not torch.isfinite(features).all():


            _CUED_EXCLUDED.append(1)
            continue
        features = features.unsqueeze(0)
        lengths = torch.as_tensor([features.shape[-1]])
        fold_predictions = [nn_mod.predict_single_model(m["network"], features, lengths, gpu=gpu)[0] for m in model]
        posteriors = torch.mean(torch.stack(fold_predictions, dim=0), dim=0).T.numpy()
        _, _, healthy_conf, murmur_conf, _ = seg_mod.double_duration_viterbi(posteriors, model[0]["network"].output_fs)
        location_predictions[name].append(murmur_conf - healthy_conf)
    if not location_predictions:
        return None, 0.0
    margin = float(np.nanmax([np.mean(v) for v in location_predictions.values()]))
    return margin, 1.0 if margin > 0 else 0.0


def _score_heartech(tc, model, recordings):
    """HearTech+ run_challenge_model, murmur part (interval 1.0 s)."""
    import torch.nn.functional as Fn

    device, preprocessor, classifier = model
    cfg = sys.modules["config"].PREPROCESSING_CFG
    best, native = 0.0, 0.0
    with torch.no_grad():
        for recording, _loc in recordings:
            specs, _q = preprocessor(recording, 4000, interval=1.0)
            specs = [s.to(device) for s in specs]
            pred = tc.recording_murmur_diagnose(specs, classifier, ["Present", "Unknown", "Absent"], 1.0)
            probs = Fn.softmax(classifier(specs), -1).cpu().numpy()
            loc = tc.calc_pred_locations(probs, window_size=cfg["length"], interval=1.0, freq=cfg["frequency"])
            dur = np.bincount(loc, minlength=3) / cfg["frequency"]
            unknown = dur[1] / dur.sum() > 0.8
            assert pred == (1 if unknown else (0 if dur[0] >= 3 else 2)), "duration rule out of sync with the entry"
            if not unknown:
                best = max(best, float(dur[0]))
            native = max(native, 1.0 if pred == 0 else 0.0)
    return best, native


def run_challenge_entry_experiment(args, exp, pipeline_output_dir=None):
    import shutil
    import tempfile

    entry = exp["challenge_entry"]
    smoke = bool(getattr(args, "challenge_smoke", False) or os.environ.get("CHALLENGE_SMOKE") == "1")
    t0 = time.time()
    timing = {}
    base_dir = os.path.abspath(pipeline_output_dir or getattr(args, "output_dir", "."))
    out_dir = os.path.join(base_dir, exp["name"])
    model_dir = os.path.join(out_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    data_root = (os.path.dirname(args.db_path) if getattr(args, "db_path", None) and os.path.exists(args.db_path)
                 else "/kaggle/input/mumurdetection")
    db_path = args.db_path if getattr(args, "db_path", None) and os.path.exists(args.db_path) else _locate_db(data_root)
    roots = _challenge_search_roots(args)
    work = tempfile.mkdtemp(prefix=f"{entry}_")
    set_seed(getattr(args, "seed", 42))


    deterministic_before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)

    _ensure_pip(CHALLENGE_ENTRIES[entry]["pip"])
    import matplotlib

    matplotlib.use("Agg", force=True)
    code_dir, patches, zip_sha = _challenge_source(entry, roots, work, smoke)
    labels_dir = _circor_labels_dir(roots)
    train_records, val_records = build_records(db_path)
    if smoke:
        train_records = _smoke_subset(train_records, db_path, labels_dir)
    train_folder = os.path.join(work, "training_data")
    n_pat, n_rec = _build_circor_training_folder(db_path, train_records, labels_dir, train_folder)
    logger.info("Challenge entry: {}: training folder with {} patients / {} recordings", entry, n_pat, n_rec)
    sets, P_phases = _challenge_eval_sets_phases(db_path, val_records, smoke)
    timing["prepare"] = round(time.time() - t0, 1)
    gpu = torch.cuda.is_available()

    results = {"entry": entry, "zip_sha256": zip_sha, "patches": patches, "smoke": smoke,
               "train_patients": n_pat, "train_recordings": n_rec, "temperature_scaling": False}
    patient_rows = []
    with _ChallengeModules(code_dir):
        import team_code as tc

        t = time.time()
        if entry == "CUEDAcoustics":
            tc.train_challenge_model_full(train_folder, model_dir, 1, gpu=gpu)
        else:
            tc.train_challenge_model(train_folder, model_dir, 1)
        timing["train"] = round(time.time() - t, 1)

        t = time.time()
        if entry == "CUEDAcoustics":
            import src.neural_networks as nn_mod
            import src.segmenter as seg_mod

            model = [{"network": nn_mod.load_single_network_fold(model_dir, fold)} for fold in range(5)]
            for m in model:
                m["network"].to("cuda" if gpu else "cpu")
            score = lambda recs: _score_cued(nn_mod, seg_mod, model, recs, gpu)
            results["score_definition"] = "max over locations of mean(murmur_conf - healthy_conf); > 0 is the entry's Present"
        else:
            from data import Preprocessor
            from HMSSNet import Hierachical_MS_Net
            import config as hcfg

            device = "cuda" if gpu else "cpu"
            ck = torch.load(os.path.join(model_dir, "murmur_classifier.pth"), map_location=device)
            clf = Hierachical_MS_Net(num_classes=hcfg.DATASET_CFG["num_murmur_classes"], **hcfg.MODEL_CFG).to(device)
            clf.load_state_dict(ck["model_state_dict"])
            clf.eval()
            model = (device, Preprocessor(mode="test", **hcfg.PREPROCESSING_CFG), clf)
            score = lambda recs: _score_heartech(tc, model, recs)
            results["score_definition"] = "longest predicted-Present duration (s) among non-Unknown recordings; >= 3 s is the entry's Present"

        for cohort, patients in sets.items():
            y, s, s_native = [], [], []
            excluded_before = len(_CUED_EXCLUDED)
            undecodable, edge_trimmed, dropped_patients = 0, 0, 0
            for pid, label, recs in patients:
                audio = []
                for src, loc in recs:
                    try:
                        x = _int16_at_4k(src)
                    except Exception as decode_err:
                        undecodable += 1
                        logger.warning("Challenge entry: {} {}: undecodable recording skipped ({})", cohort, pid, decode_err)
                        continue


                    xs = _strip_edge_zeros(x) if entry in CHALLENGE_STRIP_EDGE_ZEROS and np.any(x) else x
                    edge_trimmed += int(len(xs) != len(x))
                    audio.append((xs, loc))
                if not audio:
                    dropped_patients += 1
                    continue
                cont, nat = score(audio)
                y.append(label)
                s.append(cont)
                s_native.append(nat)
                import hashlib as _hl
                row = {"cohort": cohort, "label": label, "score": cont, "native": nat,
                       "patient_id": pid if cohort == "physionet22_val" else _hl.sha256(("ohh-challenge|" + str(pid)).encode()).hexdigest()[:12],
                       "echo": None, "patient_key": pid}
                if cohort in PHASES:
                    e1, e2 = P_phases.label_echo[pid], P_phases.label_echo_murmur[pid]
                    row.update(label=(None if label < 0 else label), echo=(None if np.isnan(e1) else int(e1)),
                               echo_murmur=(None if np.isnan(e2) else int(e2)), institution=PH_INST.get(P_phases.institution[pid], "other"))
                patient_rows.append(row)
            no_score = sum(v is None for v in s)
            if cohort in PHASES:  # the AUROCs of the phases (triage and echo) are computed after the loop
                results[cohort] = {"n_patients": len(y), "n_recordings": sum(len(recs) for _p, _l, recs in patients),
                                   "recordings_excluded": len(_CUED_EXCLUDED) - excluded_before, "patients_without_usable_recording": no_score,
                                   "recordings_undecodable": undecodable, "recordings_edge_zeros_trimmed": edge_trimmed,
                                   "patients_dropped_no_audio": dropped_patients}
                logger.info("Challenge entry: {} {}: {} patients scored", entry, cohort, len(y))
                continue
            if no_score:
                floor = min(v for v in s if v is not None) - 1.0
                s = [floor if v is None else v for v in s]
            auc, auc_ci = _patient_auc_with_ci(y, s)
            auc_n, auc_n_ci = _patient_auc_with_ci(y, s_native)
            results[cohort] = {"auc": auc, "auc_ci": auc_ci, "n_patients": len(y),
                               "n_recordings": sum(len(recs) for _p, _l, recs in patients),
                               "auc_native": auc_n, "auc_native_ci": auc_n_ci,
                               "recordings_excluded": len(_CUED_EXCLUDED) - excluded_before,
                               "patients_without_usable_recording": no_score,
                               "recordings_undecodable": undecodable,
                               "recordings_edge_zeros_trimmed": edge_trimmed,
                               "patients_dropped_no_audio": dropped_patients}
            logger.info("Challenge entry: {} {}: AUROC {:.4f} (native {:.4f}), n={}", entry, cohort, auc, auc_n, len(y))
        timing["score"] = round(time.time() - t, 1)

    torch.use_deterministic_algorithms(deterministic_before)
    import importlib.metadata as md

    versions = {"python": sys.version.split()[0]}
    for pkg in ("torch", "torchaudio", "numpy", "scipy", "pandas", "scikit-learn", "librosa", "catboost",
                "Cython"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    results["versions"] = versions
    with open(os.path.join(out_dir, "patient_scores.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cohort", "patient_id", "label", "echo", "echo_murmur", "institution", "score", "native"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(patient_rows)
    shutil.rmtree(work, ignore_errors=True)
    scored_keys = {r["patient_key"] for r in patient_rows if r["cohort"] in PHASES}
    results["phase_patients_expected"] = int(len(P_phases))
    results["phase_patients_scored"] = int(len(scored_keys))
    results["phase_complete"] = bool(smoke or (scored_keys == set(P_phases.index) and
                                                sum(results[c]["recordings_undecodable"] for c in PHASES if c in results) == 0))
    if not results["phase_complete"]:
        logger.warning("Challenge entry: {}: not every phase patient was scored (see phase_patients_scored)", entry)
    results["phase_metrics"] = _challenge_phase_metrics(patient_rows, P_phases)
    results["timing_seconds"] = timing
    return results


# AST evaluation
EVAL_SNAPSHOT = "f826b80d28226b62986cc218e5cec390b1096902"
EVAL_BASE_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
EVAL_PREPROC = dict(sample_rate=16000, normalize=True, remove_dc=True, pre_emphasis=0.97, bandpass_low=20.0,
                    bandpass_high=1200.0, rms_normalize=True, rms_target=0.1, trim_silence=True, trim_db=-40.0,
                    max_duration_seconds=10.0, is_train=False)
EVAL_STOCK = "00_dryrun_audioset_zeroshot"  # the unmodified AudioSet model ("Heart murmur" logit on raw audio)
EVAL_UNSUPPORTED = {"00b_dryrun_audioset_zeroshot_stdpreproc"}  # zero-shot variant with other preprocessing


_EVAL_FE = {}


class _StrictEvalLogger:
    """A recording that cannot be loaded must stop the run, not be scored as 1 s of silence."""

    def info(self, *a, **k):
        pass

    debug = info

    def warning(self, msg, *a, **k):
        raise RuntimeError("pipeline warning (a recording would have been scored as silence): "
                           + (msg.format(*a) if a else str(msg)))

    error = exception = warning


def _eval_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _eval_find_db(args):
    """The combined database: --db_path, else a database under /kaggle/input that has the dataset_info table."""
    if args.db_path and os.path.isfile(args.db_path):
        return args.db_path
    for cand in sorted(glob.glob("/kaggle/input/**/*.db", recursive=True)):
        try:
            con = sqlite3.connect("file:" + cand + "?mode=ro", uri=True)
            ok = bool(con.execute("SELECT 1 FROM sqlite_master WHERE name = 'dataset_info'").fetchone())
            con.close()
        except sqlite3.Error:
            continue
        if ok:
            return cand
    return None


def _eval_weight_roots(args):
    roots = [r for r in (args.weights_root or []) if os.path.isdir(r)]
    if not roots and os.path.exists("/kaggle/input"):
        roots = sorted(d for d in glob.glob("/kaggle/input/**", recursive=True)
                       if os.path.isdir(d) and "ast-weights" in os.path.basename(d))
    return roots


def _eval_resolve_weights(roots, experiment):
    for root in roots:
        base = os.path.join(root, experiment)
        for cand in (os.path.join(base, "best_model"), base):
            if os.path.isfile(os.path.join(cand, "config.json")):
                return cand
        ck = sorted(d for d in glob.glob(os.path.join(base, "checkpoint-*")) if os.path.isfile(os.path.join(d, "config.json")))
        if len(ck) == 1:
            return ck[0]
    return None


def _eval_features(items, data_root, snapshot, batch_size, num_workers):
    """Prepare and cache the model inputs for evaluation."""
    from torch.utils.data import DataLoader
    if snapshot not in _EVAL_FE:
        _EVAL_FE[snapshot] = AutoFeatureExtractor.from_pretrained(EVAL_BASE_MODEL, revision=snapshot)
    collator = DataCollatorAST(_EVAL_FE[snapshot], data_root, FeatureConfig(**EVAL_PREPROC), 1024)
    loader = DataLoader(items, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collator,
                        timeout=600 if num_workers > 0 else 0)
    out = []
    for batch in loader:
        x = batch["input_values"]
        if not torch.isfinite(x).all():
            raise RuntimeError("non-finite input features")
        out.append(x.clone())
        if sum(len(b) for b in out) // 2000 != (sum(len(b) for b in out) - len(x)) // 2000:
            print(f"      features: {sum(len(b) for b in out)}/{len(items)} recordings", flush=True)
    return out


def _eval_score(experiment, model_dir, items, data_root, device, batch_size, fp16, snapshot, num_workers, model_obj=None, feats=None):
    """Score recordings and return two logits per recording."""
    from transformers import ASTForAudioClassification
    from torch.utils.data import DataLoader
    if snapshot not in _EVAL_FE:
        _EVAL_FE[snapshot] = AutoFeatureExtractor.from_pretrained(EVAL_BASE_MODEL, revision=snapshot)
    fe = _EVAL_FE[snapshot]
    murmur_idx = None
    if feats is not None and experiment == EVAL_STOCK:
        raise ValueError("cached features are for trained models; the stock model uses raw audio")
    if model_obj is not None:
        model = model_obj
        collator = DataCollatorAST(fe, data_root, FeatureConfig(**EVAL_PREPROC), 1024)
    elif experiment == EVAL_STOCK:
        model = ASTForAudioClassification.from_pretrained(EVAL_BASE_MODEL, revision=snapshot)
        idx = [k for k, v in model.config.id2label.items() if v.strip().lower() == "heart murmur"]
        if len(idx) != 1:
            raise RuntimeError("expected exactly one AudioSet class named 'Heart murmur'")
        murmur_idx = int(idx[0])
        collator = DataCollatorASTRaw(fe, data_root, sample_rate=16000, max_length=1024)
    else:
        model, info = ASTForAudioClassification.from_pretrained(model_dir, output_loading_info=True)
        bad = {k: v for k, v in (info or {}).items() if v}  # missing, unexpected or mismatched weights, load errors
        if bad:
            raise RuntimeError(f"{model_dir}: weights did not load cleanly (a head could be randomly initialised): "
                               + str({k: list(v)[:3] for k, v in bad.items()}))
        if model.config.num_labels != 2:
            raise RuntimeError(f"{model_dir} does not have a two-class head")
        collator = DataCollatorAST(fe, data_root, FeatureConfig(**EVAL_PREPROC), 1024)
    model.eval().to(device)
    if feats is not None:
        if sum(len(b) for b in feats) != len(items):
            raise RuntimeError("cached features and items differ in length")
        loader = ({"input_values": b} for b in feats)
    else:
        loader = DataLoader(items, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collator,
                            timeout=600 if num_workers > 0 else 0)
    out, done = [], 0
    for batch in loader:
        x = batch["input_values"]
        if not torch.isfinite(x).all():
            raise RuntimeError("non-finite input features")
        with torch.inference_mode():
            if fp16 and str(device).startswith("cuda"):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    lg = model(input_values=x.to(device)).logits
            else:
                lg = model(input_values=x.to(device)).logits
        lg = lg.float().cpu().numpy()
        if murmur_idx is not None:
            z = lg[:, murmur_idx]
            lg = np.stack([np.zeros_like(z), z], axis=-1).astype(np.float32)
        out.append(lg)
        before = done
        done += lg.shape[0]
        if done // 1000 != before // 1000 or done == len(items):
            print(f"      {experiment}: {done}/{len(items)} recordings", flush=True)
    if model_obj is None:
        del model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return np.concatenate(out, axis=0)


EXPERIMENT_LINEUP = {  # experiment: (kaggle_version, weights_sha256 or "", physionet22_val_auroc_T1)
    "00_dryrun_audioset_zeroshot": ("124", "", "0.7743"),
    "00b_dryrun_audioset_zeroshot_stdpreproc": ("126", "", "0.6614"),
    "01_prod_processing_trainer_frozen": ("120", "6d5db8ab301e5c86b22580d1d45a56f808aef5d9c54c3f503bf977d354832eac", "0.8438"),
    "02_prod_processing_trainer_unfrozen": ("120", "3d65daa31ae64d9e9779b78d4cc0fde7157643fb884e1f76ee1b7a181f6e85f7", "0.9635"),
    "03_prod_processing_trainer_progressive": ("120", "466c234f3c3658f7bd998a44cd5311574c302b903690537674c3d66d07efaf11", "0.8664"),
    "04_prod_focal_loss": ("128", "bdae83b8cd09a35b8ab04b5781d4b25fededcf0af2be3ebc7e7e6828438de301", "0.9674"),
    "05_prod_spec_augment": ("128", "67571b430bac5f46b23236c7d1acb41b157155aad4acdada961d6316af4f6b1f", "0.966"),
    "06_prod_noise_025": ("128", "c81cdf2f17a1707dea3d118cdaf9314b69424cdd1f0dc643352cbd86d1e2a182", "0.9569"),
    "07_prod_noise_100": ("128", "5a3534ec62488bbedfb51e2bd34b0fcffee9d032f34b04f998817b701c3873a6", "0.9606"),
    "08_prod_noise_500": ("128", "700549bb34ef104e89a5f4396fe04bdab4f118757401525d3e87e22894bf2a38", "0.9433"),
    "09_prod_noise_mixed": ("128", "ae661aafa290af96dd9a86849d68a7476a2493bdc9174d2fde907c68f5bc564d", "0.9722"),
    "10_prod_polarity_flip": ("128", "3d65daa31ae64d9e9779b78d4cc0fde7157643fb884e1f76ee1b7a181f6e85f7", "0.9635"),
    "11_prod_gain_jitter": ("120", "2209f90d4017d801207841b869f83dfae0642f23bbac561b4d8ca0cef968e6ff", "0.9522"),
    "11b_prod_gain_jitter_mild": ("132", "fb7a488158c237ebf4ebb50183de1d6135cfd3caf825b0bfef1e1fadc0eaf693", "0.961"),
    "11c_prod_gain_jitter_extreme": ("132", "2f262427287b594b371db0c474f92b1051cc472136fef51601e7d3b67fcddba2", "0.9701"),
    "12_prod_mixup": ("128", "039b6f769e4580cb028b56d96a2f7fef819480477691e8fdf5cfdce362747e0f", "0.974"),
    "13_prod_hpss_eq": ("128", "65f2eb33adb45cb88887713190d18bb5e50ad4b41328ade928b528ea5485840c", "0.96"),
    "14_prod_cardiac_crop": ("128", "502e5cadb7b15843e4edb573d9468c84397bfee77edf6ad0084da978b57c4d7e", "0.9786"),
    "15_prod_resp_am": ("128", "e1afb47443311ab84e2c29484a1b3c80ea8535d3bddfb435c624137617dfaa1b", "0.9454"),
    "16_prod_quality_weight": ("130", "0ccc5ca8cd3807ef1379a25c7a63f97e4289b6cf3e514f826d66f38125cb081e", "0.9713"),
    "17_prod_spec_moderate": ("130", "5d56bd6d389b6b361ea6a45155be4f35e42b4c0e7be33de6f6e790c205594b93", "0.9703"),
    "18_prod_spec_aggressive": ("130", "2eda1fae226985e2ef9089ac8ac1ae12234a4c4e62cc55b6ccab4994629fb005", "0.9588"),
    "19_prod_spec_extreme": ("130", "96758af10ef6face4f56910ea921284d0537333a6d23ffd238463ce687743631", "0.9645"),
    "20_prod_cspec_light": ("130", "83325f1078f969bf4fd66fd622e7d36a4fbfa40be77a4c9fac307fa437178a8a", "0.9734"),
    "21_prod_cspec_moderate": ("130", "bac316def01fb07a003050697e690d0efcb801625183ca4afb15444bd06b8536", "0.9747"),
    "22_prod_cspec_aggressive": ("130", "6329cb02cbf7f5134c1f65b8b035172ecc2b9393ce836f767aa116f9ebe7c662", "0.9747"),
    "23_prod_cspec_ultra_light": ("130", "8cce19d5149cff9224fa8646204949b6d8cbb28fe19266ab752c45f918ee7772", "0.9683"),
    "24_prod_spec_noisemixed": ("132", "b5fb86145fd231295963314d0273a115f18f76898378daf8510215163aa09326", "0.9637"),
    "25_prod_spec_noise025": ("132", "4243e4fce252e4fee46e3f79498f9974cf0874975cea1ebdf7e0bf58c43d33fe", "0.9658"),
    "26_prod_spec_noise100": ("132", "147f6fea5ba67802de1393ab12ad725f922b3d585eadc088d8cc17c6ef342103", "0.9685"),
    "27_prod_spec_noise500": ("132", "7c27eafcdc2d80703bcc9f9d23ac88ec80ff20ac1150e9297da44f89dfb1f670", "0.9392"),
    "28_prod_spec_focal": ("132", "d1089b06a4f1200769cca711ebf665d6d6eec1a10562ac8d62ed345baac719c6", "0.9621"),
    "29_prod_noisemixed_focal": ("132", "e23bec77e1197603d4906367277600cac87132f69b41202d1d04b45e0bb03add", "0.9697"),
    "30_prod_noise025_focal": ("132", "3c28bec6fb4223540e4826b7d3e93d688abe742de7c864201a3690febb17deef", "0.9689"),
    "31_prod_noise100_focal": ("132", "c171a5d35538b484c6e1a01f07de513368f85fbb36b8720c1e5117568be16ade", "0.9639"),
    "32_prod_noise500_focal": ("132", "6ac0762fbef18c70d2a8f5739756b2d453624e166d07e080cfe385ab8c23a47d", "0.9617"),
    "33_prod_hpss_noisemixed": ("134", "e709aab5b7cf85939cb49fa32c04b41ebd4476bb839338cf08bfb256bed5e31f", "0.9557"),
    "34_prod_hpss_noise025": ("134", "d490d0e0fc376cab8912203f5cdb615b57253fa7bb6fc6b40e11ee0ceb21a616", "0.9736"),
    "35_prod_hpss_noise100": ("134", "c6738ed6ef26819505c61fbf04ac72413e3e97c59b9e6326250f5a3448e35e51", "0.9738"),
    "36_prod_hpss_noise500": ("136", "2eb46086a6e623453780dbd293d7a11e58fb958fb59560e0eda2a0d380784231", "0.9505"),
    "37_prod_hpss_spec": ("136", "ed2b968ae010e1f2ebe369f83764ca94695583627b8a7a7dcf23360c0b6a6d17", "0.9674"),
    "38_prod_hpss_cspec_ultra_light": ("136", "db5c40afff79aed67a175f019c28170ce62530f15aefc05001ac77f78bdff5b6", "0.9575"),
    "39_prod_hpss_focal": ("136", "3342e65d8e91f8162b2a6ce8f24ba938e567629d12f9d3bdb750db9186c15905", "0.9711"),
    "40_prod_cspec_ultra_light_noisemixed": ("138", "6184924b03900cb84fb6f8109fcd49998b8d23a9dbb65415857b0422a6dc82fd", "0.9672"),
    "41_prod_cspec_ultra_light_noise025": ("138", "e918c8102efe12b788e0f9b98aa3675d97fcbdec14996af3b0d3ccd64405d347", "0.9567"),
    "42_prod_cspec_ultra_light_noise100": ("138", "c5d444df880c5c113015ca114491904deb73322a1b9656384ac82d777f45d8a6", "0.9691"),
    "43_prod_cspec_ultra_light_noise500": ("138", "3d0c85fad3c8d15e81d133a76d34dc437ebe91f95929ef784b8e9b50ac73c770", "0.9538"),
    "44_prod_cspec_ultra_light_focal": ("138", "b33d3aa35efa2d82533379d03813ac5455ef4a77fe1b59f6f51796145e7ef32e", "0.9557"),
    "45_prod_gain_jitter_noisemixed": ("140", "969738fa5e113445a1e0cb99b65f4ef2d4ff82508378d03aca05f936c5eb8125", "0.9613"),
    "46_prod_gain_jitter_noise025": ("140", "c076393046f03a635fb44072a84d7421d59af6870c07cefb682950d4fd703577", "0.9666"),
    "47_prod_gain_jitter_noise100": ("140", "e9c54089e139d5c8a4988a2eeb8ce0f1cc6f8d11eb5efe3f9881e4cdaa13a2f3", "0.965"),
    "48_prod_gain_jitter_noise500": ("140", "c873e1b7883c12f1da4727fe09a84c589c4c8cbb9dc0a24117f46c20f4c2792b", "0.9563"),
    "49_prod_gain_jitter_focal": ("140", "0293e9772c0f34499d145696805adcee98e7e0d42b3b063adbea3ade034714e0", "0.9728"),
    "50_prod_gain_jitter_hpss": ("140", "57eba547b237885cb40592b5ce1c9d9c4b4f226c113c4405e05d1e2d3461603c", "0.9683"),
    "51_prod_gain_jitter_cardiac_crop": ("140", "920f49a42661fba27d6ebc5541769d752199de06cf6e1685254bf87f48ddf95a", "0.9547"),
    "52_prod_gain_jitter_spec": ("140", "126872213ba252422775cc4c46dee2aa060be00baeee7cbce5a6fe98127cd648", "0.9542"),
    "53_prod_gain_jitter_cspec_ultra_light": ("142", "84fe57eda4ee44da2b75d55f4fb3a79ca1d4fc0ae0ef027db83f823ceceaf8fe", "0.958"),
    "54_prod_gain_jitter_quality_weight": ("142", "e146fde98d66fdf7d5741b7646f7eb08df23e2a20012012bf116a1a74e93c902", "0.9716"),
    "55_prod_cardiac_crop_noisemixed": ("142", "fa93d826f0e16ae5cf6dbee8cc9335d13425bca50447fd86f1e8d45cb6da33f6", "0.9753"),
    "56_prod_cardiac_crop_noise025": ("142", "e4b69f3f7964597b0795e9014159df17f9500f9b0bd61b45a576d6ed26b0777d", "0.9703"),
    "57_prod_cardiac_crop_noise100": ("142", "10002f48645fefcbd4a1befff50ba9b0a9ddca153aba70a9cf71a4706118112d", "0.9703"),
    "58_prod_cardiac_crop_noise500": ("142", "3b266d1784fadf3b685aabb6fb09b25a9fc3c0eaeaffcb70dae4b9feb9230423", "0.9611"),
    "59_prod_cardiac_crop_focal": ("142", "18154c4c3aa0af9ec4abf568b62f5417be52c3951b7df401bbaf73b38f57f55e", "0.9561"),
    "60_prod_cardiac_crop_hpss": ("142", "fcaadb6bab0207426a434023fcff35c54a92b130e1cc1c841c1e2dbdf49cf1cc", "0.9522"),
    "61_prod_cardiac_crop_spec": ("142", "d937348ed18158b1458731e5160533f8a8c1f07d19414205e0f6f1219a961d9f", "0.9557"),
    "62_prod_cardiac_crop_cspec_ultra_light": ("144", "482dd037f59013c9d353a92696b186457e8550bdbe83c8158fb1705b5e05f540", "0.9567"),
    "63_prod_cardiac_crop_quality_weight": ("144", "ce4eb9a153439d001831632b9129256609efbd05837941d6cfcf96d18881965a", "0.9629"),
    "64_prod_quality_weight_noisemixed": ("144", "4f42dd602f8d0855791ea7f724888bb20183bca704e2a1d6fa7cfa694f396186", "0.9526"),
    "65_prod_quality_weight_noise025": ("144", "7f3e6d3b3b7c3621c82caadd3769e2115143da6f6ec684c935f04da76e450e4e", "0.9565"),
    "66_prod_quality_weight_noise100": ("144", "850d70474d3ab25327de9a93df1e8d40db030217a2c2117b9afab4f33a8e1bc7", "0.965"),
    "67_prod_quality_weight_noise500": ("144", "8dbd4c5473864b71a513714d4007b1b50ccab47b5f8837a1027ee0c091c2d80a", "0.9421"),
    "68_prod_quality_weight_focal": ("149", "c379fc7528695ee2f85c86fdac5ba3c45b9370a1a92aff55845a936bbca0bc71", "0.9687"),
    "69_prod_quality_weight_hpss": ("144", "9b7a1623c093e06fa93586046d39de15ad62ab9775cb2cceca43e9cf369e0eda", "0.9526"),
    "70_prod_quality_weight_spec": ("144", "42be63814c3b17cf2fca58239285f51aafab1d82824759854a6ea973e98d6170", "0.9627"),
    "71_prod_quality_weight_cspec_ultra_light": ("146", "04f2e368378535600e4a35845cc09f90c82aa9be44fca04a3cee070d2b824fd6", "0.9666"),
    "72_prod_hpss_noisemixed_focal": ("146", "e59883196f7fd35712e2b3affa38017970b070a5496b71aa63407e2a38e810e5", "0.9701"),
    "73_prod_hpss_noise025_focal": ("146", "2117b5db7976b6fd1b5d6ab10d26b5cda777ec25a05611e760ecdeaf508cf1a9", "0.9713"),
    "74_prod_gain_jitter_cspec_ultra_light_noise100": ("146", "2f4e243ce5b92a9ba7c3d278bd506f45a9373de84f3badd0dbf08a72b6c24c7f", "0.9582"),
    "75_prod_gain_jitter_cspec_ultra_light_noise025": ("146", "d4203a99b25173352c5854399221d76d1c5368c96b68baaa040ff8648625cac6", "0.9732"),
    "76_prod_hpss_noise100_focal": ("146", "f8f5aa469c89b80c68781246ea4d6e8d3865237d100f5525b27db685570ba81c", "0.9656"),
    "77_prod_cardiac_crop_noisemixed_focal": ("148", "595af861eca7611dd093a119981193e962685ca27a97a7bb5517341e36531f86", "0.9746"),
    "78_prod_gain_jitter_hpss_focal": ("148", "ff05183b47e1a5db4cc4d38b89e05623ba5fac0bea68e30301922eac1b8368ce", "0.9646"),
}


def run_challenge_only(args, output_dir):
    """Retrain and evaluate both Challenge entries."""
    args.db_path = _eval_find_db(args)
    if not args.db_path:
        print("ERROR: no combined database found. Pass --db_path or use data/phases_circor.db.", flush=True)
        return 1
    out = getattr(args, "eval_out", None) or os.path.join(output_dir, "challenge_eval")
    os.makedirs(out, exist_ok=True)
    smoke = bool(getattr(args, "challenge_smoke", False) or os.environ.get("CHALLENGE_SMOKE") == "1")
    failed = 0
    for name, entry in [("81_cmp_heartech", "HearTech"), ("80_cmp_cued_acoustics", "CUEDAcoustics")]:
        res_path = os.path.join(out, f"results_{name}.json")
        if os.path.isfile(res_path):
            with open(res_path) as handle:
                previous = json.load(handle)
            if (previous.get("status") == "SUCCESS" and previous.get("phase_complete")
                    and previous.get("smoke") == smoke):
                print(f"[{name}] already finished; skipping", flush=True)
                continue
        try:
            res = run_challenge_entry_experiment(args, {"name": name, "challenge_entry": entry}, pipeline_output_dir=out)
            if not res["phase_complete"]:
                raise RuntimeError("Challenge entry did not score every phase patient.")
            res["status"] = "SUCCESS"
            shutil.rmtree(os.path.join(out, name, "model"), ignore_errors=True)  # keep scores and results, not the trained models
        except Exception as e:  # one entry failing must not lose the other
            res = {"status": f"failed: {type(e).__name__}: {e}"}
            failed += 1
            print(f"[{name}] FAILED: {e}", flush=True)
        json.dump(res, open(res_path, "w"), indent=1, default=str)
        if res.get("status") == "SUCCESS":
            pm = res["phase_metrics"]["score"]
            print(f"[{name}] CirCor val {100 * res['physionet22_val']['auc']:.1f}, " + ", ".join(
                f"{k} {100 * pm[k]['auroc']:.1f}" for k in sorted(pm) if k.endswith("/all")), flush=True)
    return 1 if failed and not smoke else 0


# Phase evaluation
PHASES = ("phase_1", "phase_2")
PHASES_FROZEN = {"file_table": "e70c93614f435f7ae23e56c03f39d10fb73de1eaf59f6e2ed2fdc51a3609b71c",
                 "patient_table": "de1b31bea65b0e8f5eabbea3e6d3ab0c742c964efd375d1cd747abacdff8cd0e"}  # SHA-256 of the frozen tables (data/phases_manifest.json)
PH_INST = {"WC2023": "WC2023", "WVU": "WVU", "OBAFEMI_AWOLOWO_UNIVERSITY_AND_TEACHING_HOSPITALS": "OAUTH", "KARDIOZENTRUM": "KARDIO"}
PH_STANDARDS = (("triage", "label_triage"), ("echo", "label_echo"), ("echo_murmur", "label_echo_murmur"))
_PH_FILE_COLS = ["uuid", "sha256", "patientId", "flag_dup_cross_patient", "flag_all_zero", "flag_near_silent", "exclude_primary", "in_pool"]
_PH_PATIENT_COLS = ["phase", "institution", "label_triage", "label_echo", "label_echo_murmur", "analysis", "in_pool", "n_files_primary"]


def _ph_fmt(v):
    import pandas as pd
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return ""
    if isinstance(v, (bool, np.bool_, float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def _ph_digests(f, p):
    """Hash the frozen columns that define exclusions, labels, and pool membership."""
    import hashlib
    fl = sorted("|".join(_ph_fmt(v) for v in row) for row in f[_PH_FILE_COLS].itertuples(index=False))
    pl = sorted(pid + "|" + "|".join(_ph_fmt(v) for v in row) for pid, row in zip(p.index, p[_PH_PATIENT_COLS].itertuples(index=False)))
    h = lambda lines: hashlib.sha256("\n".join(lines).encode()).hexdigest()
    return dict(file_table=h(fl), patient_table=h(pl))


def _ph_is_phases_db(db_path):
    con = sqlite3.connect("file:" + db_path + "?mode=ro", uri=True)
    ok = bool(con.execute("SELECT 1 FROM sqlite_master WHERE name = 'phase_files'").fetchone())
    con.close()
    return ok


def _ph_load(db_path, verify=True):
    """Pool recordings (cleaned, in database row order) and pool patients of both phases. Checks the frozen digests and every
    recording's SHA-256 against its recorded value. Returns dict(P=patients, rows=[(uuid, patient, phase, blob)], f=files)."""
    import hashlib as _hl
    import pandas as pd
    import zstandard as _zs
    con = sqlite3.connect("file:" + db_path + "?mode=ro", uri=True)
    f = pd.read_sql("SELECT * FROM phase_files ORDER BY rowid", con)
    p = pd.read_sql("SELECT * FROM phase_patients ORDER BY rowid", con).set_index("patientId")
    rows = con.execute("SELECT a.uuid, a.patient_id, a.project_name, b.audio_file FROM audio_info a JOIN audio_raw_zstd b "
                       "ON a.uuid = b.uuid WHERE a.project_name IN ('phase_1', 'phase_2') ORDER BY a.rowid").fetchall()
    con.close()
    if verify and PHASES_FROZEN["file_table"]:
        dg = _ph_digests(f, p)
        if dg != PHASES_FROZEN:
            raise RuntimeError(f"the phase tables differ from the frozen ones: {dg} != {PHASES_FROZEN}")
    pool_f = f[f.in_pool == 1].set_index("uuid")
    if {r[0] for r in rows} != set(pool_f.index):
        raise RuntimeError("the stored audio and the pool in phase_files do not list the same recordings")
    pat_of = {r[0]: r[1] for r in rows}
    if any(pool_f.patientId[u] != pat_of[u] for u in pat_of):
        raise RuntimeError("patient of a recording differs between audio_info and phase_files")
    if verify:
        dc = _zs.ZstdDecompressor()
        bad = [r[0] for r in rows if _hl.sha256(dc.decompress(r[3])).hexdigest() != pool_f.sha256[r[0]]]
        if bad:
            raise RuntimeError(f"{len(bad)} stored recordings do not match their recorded SHA-256")
    P = p[(p.analysis == 1) & (p.in_pool == 1)].copy()
    if set(pat_of.values()) - set(P.index):
        raise RuntimeError("a stored recording belongs to a patient outside the analysis pool")
    return dict(P=P, rows=rows, f=f, p_all=p)


def _ph_auc(y, s):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y, s = np.asarray(y, int), np.asarray(s, float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return dict(auroc=float("nan"), auprc=float("nan"), n_pos=n_pos, n_neg=n_neg)
    return dict(auroc=float(roc_auc_score(y, s)), auprc=float(average_precision_score(y, s)), n_pos=n_pos, n_neg=n_neg)


def _ph_metric_sets(P, score, ids=None):
    """{ 'phase_1/triage/all', 'phase_1/echo/WVU', ... }: point AUROC/AUPRC per phase, reference standard and institution.
    `score` maps patients to scores. Pass `ids` to evaluate a subset."""
    out = {}
    for ph in PHASES:
        Q = P[(P.phase == ph) & P.index.isin(set(score))]
        if ids is not None:
            Q = Q[Q.index.isin(ids)]
        for std, col in PH_STANDARDS:
            Qs = Q[Q[col].notna()]
            if len(Qs) == 0:
                continue
            out[f"{ph}/{std}/all"] = _ph_auc(Qs[col].values, [score[q] for q in Qs.index])
            for inst, short in PH_INST.items():
                Qi = Qs[Qs.institution == inst]
                if len(Qi):
                    out[f"{ph}/{std}/{short}"] = _ph_auc(Qi[col].values, [score[q] for q in Qi.index])
    return out


def _eval_topk(values, k=2):
    v = sorted((float(x) for x in values), reverse=True)[: max(1, min(k, len(values)))]
    return float(np.mean(v))


def _ph_patient_scores(patients, prob):
    by = {}
    for q, pr in zip(patients, prob):
        by.setdefault(q, []).append(float(pr))
    return {q: _eval_topk(v) for q, v in by.items()}


def _ph_items(load):
    items = {ph: [] for ph in PHASES}
    pats = {ph: [] for ph in PHASES}
    for uuid_, pat, ph, blob in load["rows"]:
        items[ph].append(dict(rel_path=uuid_, label=0, is_train=False, audio_bytes=blob))
        pats[ph].append(pat)
    return items, pats


def _ph_flat(rec):
    """One CSV row from a result record (metrics keys become columns)."""
    row = dict(experiment=rec.get("experiment", ""), status=rec.get("status", ""), kaggle_version=rec.get("kaggle_version", ""),
               weights_match_lineup=rec.get("weights_match_lineup"), device=rec.get("device", ""), fp16=rec.get("fp16", ""),
               val_check_abs_diff=(rec.get("val_check") or {}).get("abs_diff", ""))
    if "physionet22_val" in rec:
        v = rec["physionet22_val"]
        row.update(physionet22_val_n=v["n_patients"], physionet22_val_auroc=v["auroc"])
    for k, v in (rec.get("metrics") or {}).items():
        name = k.replace("/", "_")
        row.update({f"{name}_auroc": v["auroc"], f"{name}_auprc": v["auprc"], f"{name}_n_pos": v["n_pos"], f"{name}_n_neg": v["n_neg"]})
    return row


def run_phases_eval(args, output_dir):
    """Score saved weights on the CirCor validation split, Phase 1 and Phase 2 (blind). Returns an exit code."""
    run_start = time.time()
    args.db_path = _eval_find_db(args)
    if not args.db_path or not _ph_is_phases_db(args.db_path):
        print("ERROR: no phases database found (needs the phase_files table). Pass --db_path or attach the ohh-phases dataset.", flush=True)
        return 1
    print(f"Database: {args.db_path}", flush=True)
    code_sha = _eval_sha256(os.path.abspath(__file__))
    out_dir = args.eval_out or os.path.join(output_dir, "phases_eval")
    os.makedirs(os.path.join(out_dir, "per_experiment"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logits"), exist_ok=True)
    roots = _eval_weight_roots(args)
    print(f"Weights folders: {roots or 'none found'}", flush=True)
    smoke = int(getattr(args, "eval_smoke_patients", 0) or 0)
    names = list(args.run_only) or list(EXPERIMENT_LINEUP)
    unknown = [n for n in names if n not in EXPERIMENT_LINEUP]
    if unknown:
        print(f"ERROR: not in the experiment lineup: {unknown}", flush=True)
        return 1
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    fp16, bs = bool(getattr(args, "eval_fp16", False)), int(args.eval_batch_size)
    nw = min(2, int(getattr(args, "num_workers", 0) or 0)) if device == "cuda" else 0
    budget = float(getattr(args, "eval_time_budget_hours", 0) or 0) * 3600
    skip_stock = bool(getattr(args, "eval_skip_stock", False))
    todo = [n for n in names if n not in EVAL_UNSUPPORTED and not (skip_stock and n == EVAL_STOCK)
            and (n == EVAL_STOCK or _eval_resolve_weights(roots, n))]
    print(f"{len(todo)} of {len(names)} experiments have weights here", flush=True)
    if not todo:
        print("ERROR: no weights found. Pass --weights_root or attach the ast-weights-* datasets.", flush=True)
        return 1
    snapshot = EVAL_SNAPSHOT
    load = _ph_load(args.db_path, verify=not smoke)
    P = load["P"]
    items_ph, pats_ph = _ph_items(load)
    print("Pool: " + ", ".join(f"{ph}: {len(pats_ph[ph])} recordings / {len(set(pats_ph[ph]))} patients" for ph in PHASES), flush=True)
    _, val_records = build_records(args.db_path)
    if smoke:
        keep = set(sorted({r[2] for r in val_records if r[1] == 1})[:smoke] + sorted({r[2] for r in val_records if r[1] == 0})[:smoke])
        val_records = [r for r in val_records if r[2] in keep]
    items_val = [dict(rel_path=r[0], label=int(r[1]), is_train=False, audio_bytes=r[3]) for r in val_records]
    print(f"physionet22_val: {len(val_records)} recordings, {len({r[2] for r in val_records})} patients", flush=True)
    order = dict(val=[r[0] for r in val_records], phase_1=[i["rel_path"] for i in items_ph["phase_1"]],
                 phase_2=[i["rel_path"] for i in items_ph["phase_2"]], digests=_ph_digests(load["f"], load["p_all"]))
    json.dump(order, open(os.path.join(out_dir, "order.json"), "w"))
    dr = os.path.dirname(args.db_path)

    summary, failed, skipped = [], 0, []
    feats_sets = None
    if any(n != EVAL_STOCK for n in todo) and not getattr(args, "eval_no_cache", False):
        t_f = time.time()
        nw_feat = min(4, os.cpu_count() or 1) if device == "cuda" else 0
        print(f"extracting the model input features once ({nw_feat} workers); every model reuses them", flush=True)
        feats_sets = {"val": _eval_features(items_val, dr, snapshot, bs, nw_feat)}
        for ph in PHASES:
            feats_sets[ph] = _eval_features(items_ph[ph], dr, snapshot, bs, nw_feat)
        print(f"features ready in {time.time() - t_f:.0f} s", flush=True)

    def write_summary():
        flat = [_ph_flat(r) for r in summary]
        if flat:
            cols = []
            for row in flat:
                cols += [c for c in row if c not in cols]
            with open(os.path.join(out_dir, "phases_eval_summary.csv" if not smoke else "phases_eval_summary_smoke.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                w.writerows(flat)

    global logger
    saved_logger, logger = logger, _StrictEvalLogger()
    try:
        for exp in todo:
            res_path = os.path.join(out_dir, "per_experiment", f"{exp}.json")
            model_dir = None if exp == EVAL_STOCK else _eval_resolve_weights(roots, exp)
            if os.path.isfile(res_path) and not smoke:
                old = json.load(open(res_path))
                cur = _eval_sha256(os.path.join(model_dir, "model.safetensors")) if model_dir else None
                if old.get("code_sha256") == code_sha and old.get("weights_sha256") == cur and old.get("db_bytes") == os.path.getsize(args.db_path):
                    print(f"[{exp}] already evaluated with the same code, weights and database; skipping", flush=True)
                    summary.append(old)
                    write_summary()
                    continue
            if budget and time.time() - run_start > budget:
                skipped.append(exp)
                continue
            t0 = time.time()
            rec = dict(experiment=exp, kaggle_version=EXPERIMENT_LINEUP[exp][0], code_sha256=code_sha, db_bytes=os.path.getsize(args.db_path))
            try:
                if model_dir:
                    sha = _eval_sha256(os.path.join(model_dir, "model.safetensors"))
                    want = EXPERIMENT_LINEUP[exp][1]
                    rec["weights_sha256"] = sha
                    rec["weights_match_lineup"] = (sha == want) if want else None
                    if want and sha != want and not getattr(args, "eval_retrained", False):
                        raise RuntimeError("the weights are not the checkpoint recorded in the lineup (SHA-256 differs); not scored")
                use = feats_sets if (feats_sets is not None and exp != EVAL_STOCK) else None
                lg_val = _eval_score(exp, model_dir, items_val, dr, device, bs, fp16, snapshot, nw, feats=use["val"] if use else None)
                pm = compute_patient_metrics(logits=lg_val, labels=np.array([r[1] for r in val_records]), rel_paths=[r[0] for r in val_records],
                                             val_records=val_records, apply_temperature_scaling=False)
                rec["physionet22_val"] = dict(auroc=float(pm["auc_roc"]), auprc=float(pm["auc_pr"]), n_patients=len({r[2] for r in val_records}))
                want_val = EXPERIMENT_LINEUP[exp][2]
                if want_val and not smoke:
                    diff = abs(rec["physionet22_val"]["auroc"] - float(want_val))
                    rec["val_check"] = dict(expected=float(want_val), got=rec["physionet22_val"]["auroc"], abs_diff=diff)
                    if diff > 0.01 and not getattr(args, "eval_retrained", False):
                        raise RuntimeError(f"validation AUROC {rec['physionet22_val']['auroc']:.4f} differs from the original {float(want_val):.4f} "
                                           f"by {diff:.4f}: wrong weights or preprocessing; the phases were not scored")
                lg = {"val": lg_val}
                score = {}
                for ph in PHASES:
                    lg[ph] = _eval_score(exp, model_dir, items_ph[ph], dr, device, bs, fp16, snapshot, nw, feats=use[ph] if use else None)
                    prob = torch.softmax(torch.tensor(lg[ph]), dim=-1)[:, 1].numpy()
                    score.update(_ph_patient_scores(pats_ph[ph], prob))
                if set(score) != set(P.index):
                    raise RuntimeError("scored patients differ from the analysis pool")
                rec["metrics"] = _ph_metric_sets(P, score)
                rec.update(status="ok", device=str(device), fp16=bool(fp16 and device == "cuda"), seconds=round(time.time() - t0, 1))
                if not smoke:
                    np.savez_compressed(os.path.join(out_dir, "logits", f"{exp}.npz"), **{k: v.astype(np.float32) for k, v in lg.items()})
            except Exception as e:  # one broken experiment must not lose the others
                rec["status"] = f"failed: {type(e).__name__}: {e}"
                failed += 1
                print(f"[{exp}] FAILED: {e}", flush=True)
                import traceback
                traceback.print_exc()
            if rec.get("status") == "ok":
                json.dumps(rec)  # smoke runs write nothing; this still proves the record can be saved
            if rec.get("status") == "ok" and not smoke:
                json.dump(rec, open(res_path, "w"), indent=1)
            summary.append(rec)
            write_summary()
            if rec.get("status") == "ok":
                m = rec["metrics"]
                g = lambda k: f"{100 * m[k]['auroc']:.1f}" if k in m else "-"
                print(f"[{exp}] val {100 * rec['physionet22_val']['auroc']:.2f} | P1 triage {g('phase_1/triage/all')} echo {g('phase_1/echo/all')} "
                      f"| P2 triage {g('phase_2/triage/all')} echo {g('phase_2/echo/all')} ({rec['seconds']:.0f} s)", flush=True)
    finally:
        logger = saved_logger
    write_summary()
    if skipped:
        print(f"Time budget reached: {len(skipped)} experiments not started: {skipped}", flush=True)
    print(f"Phases evaluation: {sum(r.get('status') == 'ok' for r in summary)} of {len(todo)} done; results in {out_dir}", flush=True)
    return 1 if failed else 0


def _challenge_eval_sets_phases(db_path, val_records, smoke):
    """{set: [(patient, triage label or -1, [(audio blob, site), ...])]} for CirCor validation and both phases (pool, cleaned)."""
    load = _ph_load(db_path, verify=not smoke)
    P = load["P"]
    site = dict(zip(load["f"].uuid, load["f"].site))
    conn = sqlite3.connect(db_path, uri=True)
    loc = dict(conn.execute("SELECT uuid, recording_location FROM audio_info WHERE project_name = 'physionet22' COLLATE NOCASE"))
    conn.close()
    val = {}
    for r in val_records:
        e = val.setdefault(str(r[2]), [str(r[2]), 0, []])
        e[1] = int(r[1])
        e[2].append((r[3], loc.get(r[0]) or "UNK"))
    sets = {"physionet22_val": [tuple(v) for v in val.values()]}
    for ph in PHASES:
        by = {}
        for uuid_, pat, phase, blob in load["rows"]:
            if phase == ph:
                by.setdefault(pat, []).append((blob, site[uuid_] or "UNK"))
        sets[ph] = [(q, -1 if np.isnan(P.label_triage[q]) else int(P.label_triage[q]), recs) for q, recs in by.items()]
    if smoke:
        for k in list(sets):
            sets[k] = sets[k][:12]
    return sets, P


def _challenge_phase_metrics(patient_rows, P):
    """Point AUROCs of both Challenge scores (continuous margin and the entry's native 0/1 call) by phase, standard and institution."""
    out = {}
    for name in ("score", "native"):
        sc = {}
        vals = [r[name] for r in patient_rows if r["cohort"] in PHASES and r[name] is not None]
        floor = (min(vals) - 1.0) if vals else 0.0
        for r in patient_rows:
            if r["cohort"] in PHASES:
                sc[r["patient_key"]] = floor if r[name] is None else r[name]
        out[name] = _ph_metric_sets(P, sc)
    return out


if __name__ == "__main__":
    main()
