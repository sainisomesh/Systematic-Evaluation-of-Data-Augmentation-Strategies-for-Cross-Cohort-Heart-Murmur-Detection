# Systematic Evaluation of Data Augmentation Strategies for Cross-Cohort Heart Murmur Detection

Train Audio Spectrogram Transformers on CirCor DigiScope and evaluate them on two external study phases from One Heart Health.

## Quick start

Use CPython 3.12–3.14. The launcher installs the pinned environment and downloads the AudioSet files on first use. On Windows, use `run.bat` in place of `./run.sh`.

```bash
./run.sh --demo
```

The demo runs on synthetic data. For the CirCor workflow, create `data/`, put the public `circor.db` there, and run `./run.sh --check`. To retrain, run `./run.sh --train` on an NVIDIA GPU. The launcher downloads and verifies `circor.db` and `ICBHI_noise.zip` (the 174 ICBHI respiratory WAVs) from the Zenodo record, or you can place them in `data/` yourself. [CirCor v1.0.3](https://doi.org/10.13026/tshs-mw03) · [ICBHI respiratory sounds](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge)

The [Zenodo deposit](https://doi.org/10.5281/zenodo.24699776) covers the public CirCor subset and the ICBHI noise recordings. Five internal WAV copies differed from the published files. The deposit uses the official copies and preserves the study split and labels. Exact retraining parity remains unverified.

## Paper results

[AUROC results](results/phase_results.csv) and [screening metrics](results/screening_metrics.csv) contain aggregate estimates and 95% intervals from 2,000 patient bootstrap draws. The primary outcome is mean triage AUROC across the two phases. Sensitivity, specificity and F1 for the AST models use the conventional probability threshold of 0.5 in every cohort. Challenge entries use their native decisions. Phase 2 triage AUPRC and F1 describe the sampled evaluation pool.

To print every configuration ranked by AUROC for each evaluation set, with AUPRC, sensitivity, specificity and F1, run the following. It needs no data or GPU.

```bash
./run.sh --report
```

The report is written to `results_reproduced/report.md`.

## External evaluation

One Heart Health recordings and clinical labels are confidential. Independently rerunning the external analysis requires access approved by the data custodian. With the approved `data/phases_circor.db` and original or compatible retrained checkpoints, run:

```bash
./run.sh --evaluate --weights PATH_TO_WEIGHTS
```

Use one weights subfolder per experiment and add `--retrained` for newly trained checkpoints. The launcher also supports `--challenge` with the approved database and [CirCor annotations](https://physionet.org/content/circor-heart-sound/1.0.3/training_data/), including their checksum manifest. The raw-score analyses and precision–recall curves require the protected evaluation inputs.

## Repository contents

- `unified_murmur_pipeline.py`: data loading, preprocessing, augmentation, training and evaluation.
- `reproduce.py`, `run.sh`, `run.bat`: environment setup, data checks and the modes above.
- `data_build/`: database builder, verifier and the synthetic demo generator.
- `analysis/`: `phase_metrics.py` and `screening_metrics.py` compute the reported metrics from saved scores; `make_report.py` writes the results report.
- `figures/attribution.py`: Integrated Gradients attribution maps for CirCor validation recordings.
- `results/`: aggregate result tables.
- `tests/`: unit tests.

[MIT license](LICENSE)
