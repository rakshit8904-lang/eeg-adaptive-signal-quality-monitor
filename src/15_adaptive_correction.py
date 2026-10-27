
import numpy as np
import pandas as pd

from scipy.signal import butter, sosfiltfilt

from common import (
    RESULTS,
    FC,
    RX_FREQUENCY_ERROR_HZ,
    RX_PHASE_ERROR_DEG,
    rmse,
    snr_db,
)


def demodulate(received, fs, lo_hz, phase_rad):
    t = np.arange(received.shape[-1]) / fs
    mixed = received * (
        2.0 * np.cos(2.0 * np.pi * lo_hz * t + phase_rad)
    )

    sos = butter(
        6,
        min(30.0, fs * 0.40),
        btype="lowpass",
        fs=fs,
        output="sos",
    )
    return sosfiltfilt(sos, mixed, axis=-1)


def evaluate(clean, recovered):
    rows = []

    for i in range(clean.shape[0]):
        for j in range(clean.shape[1]):
            rows.append({
                "recording_index": i,
                "window_index": j,
                "rmse": rmse(clean[i, j], recovered[i, j]),
                "snr_db": snr_db(clean[i, j], recovered[i, j]),
            })

    return rows


def main():
    data = np.load(
        RESULTS / "02_channel.npz",
        allow_pickle=True,
    )

    clean = data["clean"].astype(float)
    received = data["received"].astype(float)
    fs = float(data["fs"])

    # Receiver conditions from common.py.
    frequency_error = RX_FREQUENCY_ERROR_HZ
    phase_error = np.deg2rad(RX_PHASE_ERROR_DEG)

    fixed = demodulate(received, fs, FC, 0.0)

    impaired = demodulate(
        received,
        fs,
        FC + frequency_error,
        phase_error,
    )

    # Oracle correction knows the exact injected LO error.
    corrected = demodulate(
        received,
        fs,
        FC + frequency_error - frequency_error,
        phase_error - phase_error,
    )

    all_rows = []

    for name, signal in [
        ("fixed_receiver", fixed),
        ("impaired_receiver", impaired),
        ("oracle_corrected_receiver", corrected),
    ]:
        for row in evaluate(clean, signal):
            all_rows.append({
                "receiver": name,
                **row,
            })

    frame = pd.DataFrame(all_rows)
    frame.to_csv(
        RESULTS / "15_adaptive_correction.csv",
        index=False,
    )

    summary = (
        frame.groupby("receiver")
        .agg(
            mean_rmse=("rmse", "mean"),
            mean_snr_db=("snr_db", "mean"),
        )
        .reset_index()
    )

    print("\nConfigured receiver test:")
    print(f"Carrier: {FC:.2f} Hz")
    print(f"Frequency error: {frequency_error:.2f} Hz")
    print(f"Phase error: {RX_PHASE_ERROR_DEG:.2f} degrees")
    print("\nResults:")
    print(summary.round(3).to_string(index=False))
    print("\nSaved:", RESULTS / "15_adaptive_correction.csv")


if __name__ == "__main__":
    main()
