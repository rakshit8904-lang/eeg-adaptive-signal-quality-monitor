# EEG DSB-SC Signal Quality Monitoring

This project implements a two-experiment EEG signal-processing and machine-learning pipeline using the 20 supplied CSV recordings.

## Dataset integrated

- 20 CSV recordings from subjects S14, S15, S17, S18 and S19.
- Four available channels per file: T7, F8, Cz and P4.
- Source sampling frequency: **200 Hz** (from the dataset information supplied earlier).
- Each file contains 24,000 samples (120 seconds at 200 Hz).
- The first column is a sample index; it is not treated as an EEG channel.
- Default channel: **Cz**, selected to keep the first complete run manageable. To process more channels, edit `csv_channels` in `config/default_config.json`, e.g. `["T7", "F8", "Cz", "P4"]`.
- CSV amplitude units are preserved as supplied. The physical unit is marked `dataset_units_unverified` because the source unit metadata was not included with the CSV files.

## Windows PowerShell setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_project.py --test
```

Run both experiments on all 20 supplied recordings:

```powershell
python run_project.py --experiment both --data ".\data\raw"
```

Run one experiment only:

```powershell
python run_project.py --experiment 1 --data ".\data\raw"
python run_project.py --experiment 2 --data ".\data\raw"
```

## Exact pipeline

1. Load EEG channel from each CSV (default Cz).
2. Preprocess: detrend, resample from 200 Hz to 512 Hz, and Butterworth bandpass filter at 1–30 Hz.
3. DSB-SC modulate the preprocessed EEG using a 100 Hz carrier.
4. **Experiment 1 only:** add exactly three configured sinusoidal interferers at 108, 113 and 121 Hz after modulation. Their offsets from the carrier are 8, 13 and 21 Hz. No AWGN is added. The three tones are three sinusoidal interference components, not three different statistical noise distributions.
5. **Experiment 1 only:** generate leading/lagging local-oscillator phase comparison plots (+25°/−25°).
6. Ideal and imperfect coherent receiver paths; the imperfect LO has the configured 0.7 Hz frequency and 25° phase offsets.
7. Estimate frequency and phase offsets from the received pilot and apply correction to the payload.
8. Offline reference-assisted scalar convex least-squares gain estimation. This is an evaluation benchmark, not a blind multi-parameter receiver estimator.
9. PDE diffusion smoothing and Fourier-domain interpretation.
10. Extract time- and frequency-domain features from the PDE-smoothed, synchronisation-corrected receiver signal.
11. Train/evaluate SVM, Random Forest, Extra Trees and Gradient Boosting on Experiment 1's simulation-derived SIR labels.
12. Learn the Markov transition matrix from the Experiment 1 training subjects only; apply transition-aware tracking to Experiment 2 predictions.

**Experiment 2:** no artificial interference is injected, and no leading/lagging comparison is run. The real recording may still contain naturally occurring acquisition noise or artefacts. Predictions are unlabelled unless independent quality ground truth is provided. AWGN is disabled in both experiments.

## Classification labels

The project uses research-informed SIR operating bands adapted from published EEG SNR quality ranges:

- GOOD: SIR >= 10 dB (representative target 15 dB)
- MODERATE: 0 <= SIR < 10 dB (representative target 5 dB)
- POOR: SIR < 0 dB (representative target -5 dB)

Reference: Grosselin et al. (2019), *Quality Assessment of Single-Channel EEG for Wearable Devices*, Sensors, 19(3), 601. https://doi.org/10.3390/s19030601

The paper reports SNR-based experimental quality ranges; this project explicitly adapts the dB boundaries to SIR because the controlled additive contaminant is sinusoidal interference. These are simulation labels, not universal clinical EEG quality thresholds or expert annotations.

## Data splitting and evaluation

The classifier uses subject-wise grouping to avoid putting windows from the same subject in both train and test folds. There are only five subjects in this supplied subset, so model performance remains preliminary. The 20 files are not 20 independent subjects. Do not claim clinical validation or broad subject generalisation.

## Expected outputs

- `outputs/experiment1/`: per-recording/channel DSB-SC plots, window-wise signal plots, receiver stages, leading/lagging phase, PDE/Fourier plots, LS methodology and per-window feature/evaluation CSVs.
- `outputs/experiment2/`: no-injected-interference signal outputs, features and per-recording metadata.
- `outputs/figures/`: window-wise amplitude, window-wise dominant frequency, SVM confusion matrix, confusion matrices for ensemble models, all-model comparison, synchronisation error and Markov transition matrix.
- `outputs/metrics/`: combined feature table, classifier metrics/summary, recovery metrics and Markov transition matrix.
- `outputs/models/`: saved final classifier models.

The window-wise signal plot displays six consecutive example windows per recording. Per-window numerical arrays can be enabled by setting `save_window_arrays` to `true` in the config, but this creates many additional files.

## Important interpretation notes

- Experiment 1 labels are generated from measured SIR under controlled synthetic interference. They are not independent clinical labels.
- Experiment 2 has no ground-truth quality labels; report model outputs as predictions only, not accuracy.
- LS gain fitting uses the known clean reference offline and must not be described as blind estimation.
- Upsampling from 200 Hz to 512 Hz creates a consistent digital modulation grid; it does not add physiological information or increase the original EEG bandwidth.
- PDE smoothing may suppress meaningful EEG transients; smoother does not automatically mean more accurate.
- The CSV physical amplitude units should be verified from the original dataset documentation before reporting absolute amplitudes in microvolts.
