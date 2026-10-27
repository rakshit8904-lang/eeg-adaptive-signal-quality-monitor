
import numpy as np
import pandas as pd

from common import RESULTS, rmse, snr_db
from scipy.signal import butter, sosfiltfilt


def demodulate(received, fs, frequency, phase):
    t = np.arange(received.shape[-1]) / fs

    mixed = received * (
        2 * np.cos(2 * np.pi * frequency * t + phase)
    )

    cutoff = min(30.0, fs * 0.40)

    sos = butter(
        6, cutoff, btype="lowpass", fs=fs, output="sos"
    )

    return sosfiltfilt(sos, mixed, axis=-1)


def main():
    data = np.load(
        RESULTS / "03_receiver.npz",
        allow_pickle=True,
    )

    clean = data["clean"].astype(float)
    received = data["received"].astype(float)
    fs = float(data["fs"])

    # Test receiver oscillator errors.
    frequency_errors = [0, 0.1, 0.5, 1.0, 1.5, 2.0]
    phase_errors_deg = [0, 10, 30, 45, 60, 90]

    rows = []

    for frequency_error in frequency_errors:
        for phase_error_deg in phase_errors_deg:
            recovered = demodulate(
                received,
                fs,
                40.0 + frequency_error,
                np.deg2rad(phase_error_deg),
            )

            rmses = []
            snrs = []

            for i in range(clean.shape[0]):
                for j in range(clean.shape[1]):
                    reference = clean[i, j]
                    estimate = recovered[i, j]

                    rmses.append(rmse(reference, estimate))
                    snrs.append(snr_db(reference, estimate))

            rows.append({
                "frequency_error_hz": frequency_error,
                "phase_error_deg": phase_error_deg,
                "mean_rmse": float(np.mean(rmses)),
                "mean_snr_db": float(np.mean(snrs)),
                "number_of_windows": len(rmses),
            })

    results = pd.DataFrame(rows)

    output_path = RESULTS / "13_receiver_robustness.csv"
    results.to_csv(output_path, index=False)

    print("\nReceiver robustness results:")
    print(
        results.sort_values(
            "mean_snr_db", ascending=False
        ).round(3).to_string(index=False)
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
