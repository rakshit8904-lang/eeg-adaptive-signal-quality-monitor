# Limitations

- The current EDF files are two runs from the same subject; no cross-subject generalization can be claimed.
- Synthetic tones are controlled channel interference, not proof of naturally occurring interference removal.
- Experiment 2 contains no injected channel interference by design. Its EEG may contain acquisition artifacts; there are no independent clean physiological labels for supervised accuracy.
- Pilot-assisted synchronization uses a calibration preamble. It is not blind synchronization and does not model all physical channel effects.
- DSB-SC is simulated digitally; no physical radio link or Raspberry Pi deployment is implemented.
- PDE smoothing may remove meaningful transients as well as rapid noise. Classifier features are extracted after PDE smoothing; the unsmoothed corrected signal is retained for receiver recovery evaluation.
- The least-squares method is a scalar, offline, reference-assisted gain benchmark; it is not a blind multi-parameter estimator.
- Markov transitions are learned from synthetic Experiment 1 training-fold labels. They describe this controlled simulation, not validated physiological state dynamics.
- SIR-based labels are simulation-defined communication labels, not clinical EEG quality labels.
