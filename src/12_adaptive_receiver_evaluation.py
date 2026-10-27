
import numpy as np
import pandas as pd

from scipy.signal import butter, sosfiltfilt

from common import (
    RESULTS,
    GRAPHS,
    FC,
    CARRIER_AMPLITUDE,
    PILOT_HZ,
    PILOT_AMPLITUDE,
    RX_FREQUENCY_ERROR_HZ,
    RX_PHASE_ERROR_DEG,
    rmse,
    snr_db,
    plot_signal,
    save_json,
)


def demodulate(received, fs, lo_hz, phase_rad):
    """Coherent DSB-SC demodulation followed by low-pass filtering."""
    t = np.arange(received.shape[-1]) / fs

    mixed = received * (
        2 * np.cos(2 * np.pi * lo_hz * t + phase_rad)
    )

    cutoff = min(30.0, fs * 0.40)

    sos = butter(
        6,
        cutoff,
        btype="lowpass",
        fs=fs,
        output="sos",
    )

    return sosfiltfilt(sos, mixed, axis=-1)


def estimate_from_pilot(fs):
    """
    Estimate receiver carrier frequency, phase, and pilot gain
    from a dedicated simulated pilot calibration burst.

    The interference frequency is assumed known, but its sine and
    cosine coefficients are estimated by least squares.
    """
    duration = 2.0
    n = int(round(duration * fs))
    t = np.arange(n) / fs

    pilot = PILOT_AMPLITUDE * np.cos(
        2 * np.pi * PILOT_HZ * t
    )

    tx = (
        CARRIER_AMPLITUDE
        * pilot
        * np.cos(2 * np.pi * FC * t)
    )

    # Simulated calibration interference.
    interference_hz = FC + 15.0

    received = (
        tx
        + 0.20
        * np.cos(
            2 * np.pi * interference_hz * t
            + np.deg2rad(40)
        )
    )

    best = None

    frequencies = np.arange(
        FC - 2.0,
        FC + 2.0001,
        0.05,
    )

    phases = np.deg2rad(
        np.arange(-180.0, 180.0, 5.0)
    )

    for frequency in frequencies:
        for phase in phases:
            template = pilot * np.cos(
                2 * np.pi * frequency * t + phase
            )

            X = np.column_stack(
                [
                    template,
                    np.cos(2 * np.pi * interference_hz * t),
                    np.sin(2 * np.pi * interference_hz * t),
                    np.ones(n),
                ]
            )

            coefficients, *_ = np.linalg.lstsq(
                X,
                received,
                rcond=None,
            )

            residual = received - X @ coefficients
            mse = float(np.mean(residual**2))

            if best is None or mse < best["mse"]:
                best = {
                    "mse": mse,
                    "frequency_hz": float(frequency),
                    "phase_rad": float(phase),
                    "coefficients": coefficients.copy(),
                }

    frequency_hz = best["frequency_hz"]
    phase_rad = best["phase_rad"]
    coefficients = best["coefficients"]

    gain = float(coefficients[0])

    # Resolve negative-gain / 180-degree phase ambiguity.
    if gain < 0:
        gain = -gain
        phase_rad += np.pi

    # Wrap phase to [-pi, pi).
    phase_rad = (
        (phase_rad + np.pi) % (2 * np.pi)
    ) - np.pi

    return {
        "mse": float(best["mse"]),
        "frequency_hz": float(frequency_hz),
        "phase_rad": float(phase_rad),
        "phase_deg": float(np.rad2deg(phase_rad)),
        "gain": float(gain),
    }


def evaluate_receiver(clean, estimate):
    """Calculate average reconstruction metrics over all windows."""
    rmses = []
    snrs = []
    amplitude_errors = []

    for i in range(clean.shape[0]):
        for j in range(clean.shape[1]):
            reference = clean[i, j]
            recovered = estimate[i, j]

            reference_rms = float(
                np.sqrt(np.mean(reference**2))
            )

            recovered_rms = float(
                np.sqrt(np.mean(recovered**2))
            )

            if reference_rms > 1e-12:
                amp_error = (
                    100.0
                    * abs(recovered_rms - reference_rms)
                    / reference_rms
                )
            else:
                amp_error = float("nan")

            rmses.append(rmse(reference, recovered))
            snrs.append(snr_db(reference, recovered))
            amplitude_errors.append(amp_error)

    return {
        "rmse_mean": float(np.mean(rmses)),
        "snr_mean_db": float(np.mean(snrs)),
        "amplitude_error_mean_percent": float(
            np.nanmean(amplitude_errors)
        ),
        "number_of_windows": len(rmses),
    }


def main():
    input_path = RESULTS / "03_receiver.npz"

    if not input_path.exists():
        raise FileNotFoundError(
            f"{input_path} not found. Run src/03_coherent_receiver.py first."
        )

    data = np.load(input_path, allow_pickle=True)

    required = ["clean", "received", "impaired", "fs"]
    missing = [
        name for name in required
        if name not in data.files
    ]

    if missing:
        raise ValueError(
            f"Missing arrays: {missing}. "
            f"Available arrays: {list(data.files)}"
        )

    clean = data["clean"].astype(float)
    received = data["received"].astype(float)
    impaired = data["impaired"].astype(float)
    fs = float(data["fs"])

    # Estimate the receiver settings from the pilot.
    estimate = estimate_from_pilot(fs)

    corrected = demodulate(
        received,
        fs,
        estimate["frequency_hz"],
        estimate["phase_rad"],
    )

    # Evaluate impaired and pilot-corrected receivers.
    metrics = {
        "impaired_LO": evaluate_receiver(clean, impaired),
        "pilot_corrected_LO": evaluate_receiver(clean, corrected),
    }

    comparison = {
        "snr_improvement_db": (
            metrics["pilot_corrected_LO"]["snr_mean_db"]
            - metrics["impaired_LO"]["snr_mean_db"]
        ),
        "rmse_reduction": (
            metrics["impaired_LO"]["rmse_mean"]
            - metrics["pilot_corrected_LO"]["rmse_mean"]
        ),
        "amplitude_error_reduction_percentage_points": (
            metrics["impaired_LO"]["amplitude_error_mean_percent"]
            - metrics["pilot_corrected_LO"]["amplitude_error_mean_percent"]
        ),
    }

    summary = {
        "pilot_estimate": estimate,
        "receiver_metrics": metrics,
        "comparison": comparison,
        "injected_frequency_error_hz": RX_FREQUENCY_ERROR_HZ,
        "injected_phase_error_deg": RX_PHASE_ERROR_DEG,
        "limitations": [
            "Calibration uses a simulated dedicated pilot burst.",
            "Interference frequency is assumed known during calibration.",
            "Estimated pilot gain is reported but is not applied to EEG output.",
            "This experiment is not hardware validation.",
            "Multiple channel conditions must be tested before claiming robustness.",
        ],
    }

    np.savez_compressed(
        RESULTS / "04_synchronized.npz",
        clean=clean,
        received=received,
        impaired=impaired,
        corrected=corrected,
        fs=np.array(fs),
        estimated_frequency_hz=np.array(
            estimate["frequency_hz"]
        ),
        estimated_phase_rad=np.array(
            estimate["phase_rad"]
        ),
        estimated_pilot_gain=np.array(
            estimate["gain"]
        ),
    )

    save_json(
        RESULTS / "04_sync_summary.json",
        summary,
    )

    # Save a per-window comparison for later analysis.
    rows = []

    for i in range(clean.shape[0]):
        for j in range(clean.shape[1]):
            for name, array in [
                ("impaired_LO", impaired),
                ("pilot_corrected_LO", corrected),
            ]:
                reference = clean[i, j]
                recovered = array[i, j]

                rows.append({
                    "recording_index": i,
                    "window_index": j,
                    "receiver": name,
                    "rmse": rmse(reference, recovered),
                    "snr_db": snr_db(reference, recovered),
                    "reference_rms": float(
                        np.sqrt(np.mean(reference**2))
                    ),
                    "recovered_rms": float(
                        np.sqrt(np.mean(recovered**2))
                    ),
                })

    pd.DataFrame(rows).to_csv(
        RESULTS / "04_sync_window_metrics.csv",
        index=False,
    )

    plot_signal(
        GRAPHS / "04_sync_comparison.png",
        {
            "clean EEG": clean[0, 0],
            "impaired receiver": impaired[0, 0],
            "pilot corrected": corrected[0, 0],
        },
        "Receiver synchronization before and after correction",
        fs,
    )

    print("\nPilot estimate:")
    print(estimate)

    print("\nReceiver metrics:")
    print(pd.DataFrame(metrics).T.round(4))

    print("\nComparison:")
    print(pd.Series(comparison).round(4))

    print("\nSaved:")
    print(RESULTS / "04_sync_summary.json")
    print(RESULTS / "04_sync_window_metrics.csv")
    print(RESULTS / "04_synchronized.npz")


if __name__ == "__main__":
    main()
