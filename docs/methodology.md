# Methodology

## Processing order

1. Load the EDF EEG channel, resample to the simulation sampling rate, detrend, and band-pass filter (1–30 Hz).
2. Segment the preprocessed EEG into non-overlapping windows.
3. Perform DSB-SC modulation of each EEG window using the 100 Hz carrier.
4. **Experiment 1 only:** add exactly three configured sinusoidal interferers to the modulated payload. The pilot preamble remains separate and clean. No AWGN is added. The three target SIR operating points are 15, 5 and −5 dB; their order is shuffled within each recording to avoid a periodic class sequence.
5. **Experiment 2:** pass the modulated payload through the channel without synthetic interferers. It still includes the receiver synchronisation experiment, but no leading/lagging phase-comparison scenarios are generated.
6. Compare ideal coherent detection with an imperfect local oscillator, estimate frequency and phase offsets from the pilot, then correct the receiver. The correction accounts for the time elapsed between the pilot and payload.
7. Run scalar convex least-squares gain estimation as an **offline reference-assisted benchmark**. It uses the clean preprocessed EEG and is not fed to the classifier or used as a blind receiver correction.
8. Apply PDE diffusion smoothing to the synchronisation-corrected receiver output and analyse its discrete Fourier response.
9. Extract the classifier feature vector from the **PDE-smoothed receiver output**. The clean reference is reserved for evaluation and SIR label generation.
10. Train/evaluate SVM, Random Forest, Extra Trees and Gradient Boosting using Experiment 1 only. Experiment 2 receives predictions only; no accuracy is calculated without independent quality labels.
11. Estimate a smoothed Markov transition matrix from the Experiment 1 training fold only, within recording boundaries. Apply the transition model separately to each Experiment 2 recording.

## Two experiments

**Experiment 1 (controlled):** Three sinusoidal interferers are added after DSB-SC modulation. Their amplitudes are scaled to produce measured SIR values around three representative operating points. No AWGN is used. Leading and lagging receiver LO phase cases are compared.

**Experiment 2 (recording-only baseline):** The same real EEG recordings are modulated and received without synthetic channel interferers or AWGN. The recording may still contain acquisition noise and artifacts. There is no independent clean physiological ground truth, so no supervised accuracy is reported.

## Synchronization

Each frame starts with a separate pilot-only preamble. The receiver forms a complex beat using its imperfect local oscillator, estimates the beat's phase slope and intercept, and derives frequency and phase offsets. The payload correction accounts for the pilot-to-payload elapsed time. This is pilot-assisted synchronization, not blind synchronization.

## Convex least-squares estimation

The implemented estimator is scalar reference-assisted gain fitting: `J(g) = sum((reference - g * recovered_signal)^2)`. Its second derivative is `2 * sum(recovered_signal^2)`, which is positive for a nonzero recovered signal. This demonstrates a convex scalar objective. It is an offline benchmark only; it is not a general multi-parameter or blind estimator.

## Research-informed quality labels

Grosselin et al. (2019), *Quality Assessment of Single-Channel EEG for Wearable Devices*, report that for their artificially contaminated EEG, SNR < 0 dB corresponds to the most contaminated condition, 0 ≤ SNR < 10 dB to moderate contamination, and SNR ≥ 10 dB to the least contaminated/high-quality condition. This project adapts those dB boundaries to **SIR** because its controlled contaminant is additive sinusoidal interference: GOOD ≥ 10 dB; MODERATE 0 to < 10 dB; POOR < 0 dB. This is an explicit SNR-to-SIR experimental adaptation, not a universal SIR standard or clinical EEG threshold. The representative target SIRs (15, 5, −5 dB) are project-selected operating points within those bands, not values prescribed by the paper.

Reference: Grosselin, F. et al. (2019). *Sensors*, 19(3), 601. https://doi.org/10.3390/s19030601

## Evaluation and limitations

The classifier features are receiver-only. Reference-assisted RMSE, MAE, correlation, reconstruction SNR and scalar LS gain are evaluation quantities only. The available EDF files are two runs from one subject, so cross-subject generalisation cannot be claimed. Synthetic sinusoidal interference does not represent every real EEG artifact type. PDE smoothing may attenuate meaningful transients.
