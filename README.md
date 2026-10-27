# EEG Adaptive Signal Quality Monitor — Software Prototype

This is a software-only simulation pipeline. It reads EEG EDF recordings, preprocesses
them, simulates DSB-SC transmission with deterministic sinusoidal interference (not AWGN),
tests coherent reception and pilot-assisted synchronization, estimates parameters,
compares PDE diffusion smoothing, extracts window features, trains classifiers, and
estimates Markov quality-state transitions.

## 1. Put your data here

Copy both EDF files into:

`data/eeg_dataset/edf/`

Expected examples:
- `S001R01(1).edf`
- `S001R02(1).edf`

## 2. Install

Use Python 3.10–3.12 in a virtual environment if possible:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 3. Run the complete pipeline

From the project root:

```bash
python src/10_run_pipeline.py
```

Individual stages can be run in order:
```bash
python src/01_load_preprocess.py
python src/02_dsb_sc_channel.py
python src/03_coherent_receiver.py
python src/04_sync_estimation.py
python src/05_least_squares.py
python src/06_pde_fourier.py
python src/07_feature_extraction.py
python src/08_ml_classification.py
python src/09_markov_adaptive.py
```

## 4. Main outputs

- `outputs/graphs/`: signal, spectrum, receiver, PDE and model plots
- `outputs/results/`: CSV and JSON experiment summaries
- Intermediate `.npz` files are saved in `outputs/results/`

## Scientific limitations

- This is a controlled software simulation, not a clinical device or hardware validation.
- The two example files have the same subject ID (`S001`); they are recordings from one subject, not independent subjects.
- The channel uses a deterministic sinusoidal interferer. It does not use AWGN in the primary experiment.
- The pilot synchronization uses a known calibration pilot, an explicit simulation assumption.
- GOOD/MODERATE/POOR labels are generated from reconstruction-SNR thresholds. They describe simulated signal quality, not health status.
- ML metrics from two recordings should be treated as exploratory. Window variants are correlated, so the reported test score is not evidence of generalization to new people.
- PDE diffusion can remove useful EEG activity. It is retained only as a comparison and is not assumed to improve performance.
