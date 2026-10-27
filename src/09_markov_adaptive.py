
import json
import numpy as np
import pandas as pd

from common import RESULTS, save_json

STATES = ["POOR", "MODERATE", "GOOD"]


def normalize_transition_counts(counts):
    """
    Normalize only rows that have observed outgoing transitions.
    Unobserved rows remain NaN, not artificial uniform probabilities.
    """
    probabilities = np.full(counts.shape, np.nan, dtype=float)

    for i in range(len(STATES)):
        total = counts[i].sum()

        if total > 0:
            probabilities[i] = counts[i] / total

    return probabilities


def build_transitions(sequence):
    """Count transitions in a genuinely ordered state sequence."""
    index = {state: i for i, state in enumerate(STATES)}
    counts = np.zeros((len(STATES), len(STATES)), dtype=int)

    for previous, current in zip(sequence[:-1], sequence[1:]):
        if previous in index and current in index:
            counts[index[previous], index[current]] += 1

    return counts


def main():
    input_file = RESULTS / "07_features.csv"
    frame = pd.read_csv(input_file)

    required = {
        "recording_index",
        "window_index",
        "scenario_id",
        "quality_label",
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing required columns in {input_file}: {sorted(missing)}"
        )

    # Each original EEG window has many simulated impairment scenarios.
    # Do NOT treat those scenarios as consecutive time points.
    #
    # For a clearly labelled illustrative temporal simulation, select one
    # impairment scenario per window, using a fixed scenario ID across windows.
    # This gives an ordered sequence of window labels, but does NOT represent
    # a measured real-world channel trajectory.
    scenario_ids = sorted(frame["scenario_id"].unique())
    scenario_scores = []

    for scenario_id in scenario_ids:
        subset = frame[frame["scenario_id"] == scenario_id]

        state_count = subset["quality_label"].nunique()
        moderate_count = (subset["quality_label"] == "MODERATE").sum()
        good_count = (subset["quality_label"] == "GOOD").sum()

        scenario_scores.append(
        (state_count, moderate_count + good_count, scenario_id)
    )

    scenario_scores.sort(reverse=True)
    selected_scenario = scenario_scores[0][2]

    selected = frame[
    frame["scenario_id"] == selected_scenario
    ].copy()

    print("Scenario state-diversity score:", scenario_scores[0])

    selected = selected.sort_values(
        ["recording_index", "window_index"]
    )

    if selected.duplicated(
        ["recording_index", "window_index"]
    ).any():
        raise ValueError(
            "More than one row exists per recording/window "
            "for the selected scenario."
        )

    sequences = []

    for recording_index, group in selected.groupby(
        "recording_index", sort=True
    ):
        sequence = group["quality_label"].astype(str).tolist()

        if len(sequence) >= 2:
            sequences.append({
                "recording_index": int(recording_index),
                "sequence": sequence,
            })

    counts = np.zeros((len(STATES), len(STATES)), dtype=int)

    for item in sequences:
        counts += build_transitions(item["sequence"])

    probabilities = normalize_transition_counts(counts)

    count_frame = pd.DataFrame(
        counts, index=STATES, columns=STATES
    )
    probability_frame = pd.DataFrame(
        probabilities, index=STATES, columns=STATES
    )

    count_path = RESULTS / "09_markov_transition_counts.csv"
    probability_path = RESULTS / "09_markov_transition_probabilities.csv"

    count_frame.to_csv(count_path)
    probability_frame.to_csv(probability_path)

    summary = {
        "states": STATES,
        "selected_scenario_id": int(selected_scenario),
        "transition_counts": counts.tolist(),
        "transition_probabilities": [
            [
                None if np.isnan(value) else float(value)
                for value in row
            ]
            for row in probabilities
        ],
        "recording_sequences": [
            {
                "recording_index": item["recording_index"],
                "number_of_windows": len(item["sequence"]),
            }
            for item in sequences
        ],
        "illustrative_policy": {
            "POOR": "resynchronize_and_reassess",
            "MODERATE": "monitor_and_reassess",
            "GOOD": "maintain_current_receiver_settings",
        },
        "limitations": [
            "The selected scenario is fixed across windows; it is not a measured channel trajectory.",
            "Transition probabilities are based on only the available EEG recordings.",
            "The rule-based policy has not been optimized or experimentally validated.",
            "Unobserved transition rows are represented as null in JSON and NaN in CSV.",
        ],
    }

    save_json(RESULTS / "09_markov_summary.json", summary)

    print("\nSelected scenario ID:", selected_scenario)
    print("\nTransition counts:")
    print(count_frame)

    print("\nTransition probabilities (NaN means no outgoing transitions):")
    print(probability_frame.round(3))

    print("\nIllustrative adaptive policy:")
    for state, action in summary["illustrative_policy"].items():
        print(f"{state} -> {action}")

    print("\nSaved:")
    print(count_path)
    print(probability_path)
    print(RESULTS / "09_markov_summary.json")


if __name__ == "__main__":
    main()
