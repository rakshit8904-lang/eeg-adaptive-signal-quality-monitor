
import json
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import skew, kurtosis

from common import (
    RESULTS,
    FC,
    CARRIER_AMPLITUDE,
    SNR_POOR_DB,
    SNR_GOOD_DB,
    rmse,
    snr_db,
)


def get_quality_label(snr):
    if snr < SNR_POOR_DB:
        return "POOR"
    elif snr < SNR_GOOD_DB:
        return "MODERATE"
    return "GOOD"


def demodulate(received, fs, lo_frequency, lo_phase):
    t = np.arange(len(received)) / fs

    mixed = received * (
        2 * np.cos(
            2 * np.pi * lo_frequency * t + lo_phase
        )
    )

    cutoff = min(30.0, fs * 0.40)

    sos = butter(
        6,
        cutoff,
        btype="lowpass",
        fs=fs,
        output="sos",
    )

    return sosfiltfilt(sos, mixed)


def extract_features(signal, fs):
    x = np.asarray(signal, dtype=float)
    centered = x - np.mean(x)

    spectrum = np.abs(
        np.fft.rfft(centered * np.hanning(len(centered)))
    ) ** 2

    frequencies = np.fft.rfftfreq(len(x), d=1 / fs)

    if len(spectrum) > 1:
        dominant_frequency = float(
            frequencies[1 + np.argmax(spectrum[1:])]
        )
    else:
        dominant_frequency = 0.0

    total_spectral_power = max(float(np.sum(spectrum)), 1e-12)

    features = {
        "rms": float(np.sqrt(np.mean(x ** 2))),
        "peak_to_peak": float(np.ptp(x)),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "dominant_frequency_hz": dominant_frequency,
        "spectral_centroid_hz": float(
            np.sum(frequencies * spectrum) / total_spectral_power
        ),
        "total_power": float(np.mean(centered ** 2)),
        "skewness": float(skew(x)) if np.std(x) > 1e-12 else 0.0,
        "kurtosis": float(kurtosis(x)) if np.std(x) > 1e-12 else 0.0,
    }

    for band, low, high in [
        ("delta", 1, 4),
        ("theta", 4, 8),
        ("alpha", 8, 13),
        ("beta", 13, 30),
    ]:
        mask = (frequencies >= low) & (frequencies < high)

        features[f"{band}_power"] = float(
            np.sum(spectrum[mask])
        )

    return features


def main():
    data = np.load(
        RESULTS / "01_preprocessed.npz",
        allow_pickle=True,
    )

    clean_windows = data["windows"].astype(float)
    fs = float(data["fs"])
    recording_names = data["recording_names"]

    # Each row will be one controlled simulation scenario.
    frequency_errors = [ 0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
    phase_errors_deg = [0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0]
    interference_amplitudes = [0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
    interference_offsets_hz = [8.0, 12.0, 15.0]

    rows = []

    for recording_index in range(clean_windows.shape[0]):
        for window_index in range(clean_windows.shape[1]):

            clean = clean_windows[recording_index, window_index]
            n = len(clean)
            t = np.arange(n) / fs

            # Repeatable scenarios for reproducible experiments.
            rng = np.random.default_rng(
                1000 + recording_index * 100 + window_index
            )

            modulated = (
                CARRIER_AMPLITUDE
                * clean
                * np.cos(2 * np.pi * FC * t)
            )

            scenario_id = 0

            for df in frequency_errors:
                for phase_deg in phase_errors_deg:
                    for interference_amp in interference_amplitudes:
                        for offset_hz in interference_offsets_hz:

                            interference_phase = rng.uniform(
                                -np.pi, np.pi
                            )

                            interference_frequency = FC + offset_hz

                            interference = (
                                interference_amp
                                * np.cos(
                                    2 * np.pi
                                    * interference_frequency
                                    * t
                                    + interference_phase
                                )
                            )

                            received = modulated + interference

                            # Impaired receiver.
                            recovered = demodulate(
                                received,
                                fs,
                                FC + df,
                                np.deg2rad(phase_deg),
                            )

                            # Reference metrics are for label generation only.
                            reference_rmse = rmse(clean, recovered)
                            reference_snr = snr_db(clean, recovered)

                            label = get_quality_label(reference_snr)

                            # Classifier receives observable recovered-signal features,
                            # not the clean reference or its error metrics.
                            features = extract_features(recovered, fs)

                            row = {
                                "recording_index": recording_index,
                                "recording_name": str(
                                    recording_names[recording_index]
                                ),
                                "window_index": window_index,
                                "scenario_id": scenario_id,
                                "quality_label": label,
                                "reference_rmse": reference_rmse,
                                "reconstruction_snr_db": reference_snr,
                                **features,
                            }

                            rows.append(row)
                            scenario_id += 1

    frame = pd.DataFrame(rows)

    output_file = RESULTS / "07_features.csv"
    frame.to_csv(output_file, index=False)

    # Report labels generated by the controlled simulation.
    class_counts = (
        frame["quality_label"]
        .value_counts()
        .reindex(["POOR", "MODERATE", "GOOD"], fill_value=0)
        .to_dict()
    )

    summary = {
        "recordings": int(clean_windows.shape[0]),
        "original_windows": int(
            clean_windows.shape[0] * clean_windows.shape[1]
        ),
        "scenarios_per_window": int(
            len(frequency_errors)
            * len(phase_errors_deg)
            * len(interference_amplitudes)
            * len(interference_offsets_hz)
        ),
        "total_simulated_examples": int(len(frame)),
        "class_counts": class_counts,
        "feature_columns": list(extract_features(clean_windows[0, 0], fs)),
        "label_rule": {
            "POOR": f"SNR < {SNR_POOR_DB} dB",
            "MODERATE": (
                f"{SNR_POOR_DB} <= SNR < {SNR_GOOD_DB} dB"
            ),
            "GOOD": f"SNR >= {SNR_GOOD_DB} dB",
        },
        "warning": (
            "These are simulated signal-quality labels, not clinical labels. "
            "Reference RMSE and SNR are targets for evaluation and must not "
            "be used as classifier input. Group related variants by their "
            "original recording/window when splitting data."
        ),
    }

    with open(
        RESULTS / "07_feature_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)

    print("\nSIMULATED DATASET CREATED")
    print("Examples:", len(frame))
    print("\nQuality class counts:")
    print(frame["quality_label"].value_counts())
    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()
