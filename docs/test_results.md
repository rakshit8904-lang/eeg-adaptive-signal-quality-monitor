# Verification record

Run performed in the build environment using the two supplied EDF recordings.

- Automated unit tests: **9 passed** (`PYTHONPATH=. python -m pytest -q`).
- End-to-end command: `python run_project.py --experiment both --data data/raw --output outputs` completed.
- Two EDF recordings were processed, with 15 windows per recording and 30 windows per experiment.
- Experiment 1 labels: 10 GOOD, 10 MODERATE and 10 POOR windows. The measured SIR values exactly matched the shuffled target levels −5, 5 and 15 dB in this run.
- Experiment 2: 30 windows marked UNLABELLED; predictions and Markov-smoothed sequences generated without claiming ground-truth accuracy.
- Mean absolute pilot frequency estimation error: approximately 0.00000042 Hz.
- Mean absolute pilot phase estimation error: approximately 0.00031 degrees.
- Held-out recording results: SVM accuracy 50.0%, Random Forest 53.3%, Extra Trees 60.0%, Gradient Boosting 60.0%, majority baseline 33.3%. These are small-sample simulation results, not evidence of clinical validity or cross-subject generalisation.
- Classifier features were extracted from the PDE-smoothed receiver output. Markov transitions were estimated from the Experiment 1 training fold only and applied separately within each Experiment 2 recording.
- AWGN was not added. Exactly three sinusoidal interferers were used in Experiment 1 and none in Experiment 2.

These results are specific to the two supplied recordings (two runs from one subject) and the configured simulation. They are not universal performance guarantees.
