from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
from scipy.fft import rfft, rfftfreq

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "eeg_dataset" / "preprocessed_eeg.npz"
GRAPHS = ROOT / "outputs" / "graphs"
RESULTS = ROOT / "outputs" / "results"
GRAPHS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

# EEG experiment settings. fs is loaded from the EDF.
AC = 1.0
FC = 40.0
MESSAGE_LOW_HZ = 1.0
MESSAGE_HIGH_HZ = 30.0
LPF_CUTOFF_HZ = 30.0

# Channel impairments
TARGET_SNR_DB = 15.0
INTERFERENCE_AMPLITUDE = 0.20
INTERFERENCE_FREQUENCY_HZ = 15.0
INTERFERENCE_PHASE_DEG = 40.0
RECEIVER_PHASE_ERROR_DEG = 30.0
RECEIVER_FREQUENCY_ERROR_HZ = 1.0

def mean_power(x):
    return float(np.mean(np.asarray(x, dtype=float) ** 2))

def rmse(reference, estimate):
    n = min(len(reference), len(estimate))
    return float(np.sqrt(np.mean((reference[:n] - estimate[:n]) ** 2)))

def add_awgn(signal, snr_db, rng):
    ps = mean_power(signal)
    pn = ps / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(pn), size=len(signal))
    actual = 10.0 * np.log10(ps / max(mean_power(noise), 1e-15))
    return signal + noise, noise, float(actual)

def lowpass(x, fs, cutoff):
    sos = butter(6, min(cutoff, fs * 0.45), btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)

def bandpass(x, fs):
    sos = butter(4, [MESSAGE_LOW_HZ, MESSAGE_HIGH_HZ], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)

def dsbsc_transmit(message, time, fc=FC, ac=AC):
    # DSB-SC: s[n] = Ac*m[n]*cos(2*pi*fc*n/fs)
    return ac * message * np.cos(2.0 * np.pi * fc * time)

def receive_dsbsc(rx, time, fs, fc, phase_deg=0.0, delta_f_hz=0.0):
    # LO frequency = fc + delta_f; phase can lead (+) or lag (-).
    lo = 2.0 * np.cos(
        2.0 * np.pi * (fc + delta_f_hz) * time + np.deg2rad(phase_deg)
    )
    mixer = rx * lo
    baseband = lowpass(mixer, fs, LPF_CUTOFF_HZ) / AC
    return bandpass(baseband, fs), mixer

def gain_align_for_evaluation(reference, estimate):
    # Evaluation-only gain alignment; uses the clean reference, not a real receiver.
    denom = np.dot(estimate, estimate)
    if denom < 1e-15:
        return estimate.copy()
    return estimate * (np.dot(reference, estimate) / denom)

def reconstruction_snr(reference, estimate):
    err = reference - estimate
    return float(10 * np.log10(
        max(mean_power(reference), 1e-15) / max(mean_power(err), 1e-15)
    ))

def presentation_reference_demo():
    # Original presentation reference parameters: Fs=10 kHz, fm=10 Hz, fc=1 kHz.
    fs0, am, fm, ac0, fc0, duration = 10000.0, 2.0, 10.0, 1.0, 1000.0, 0.5
    t0 = np.arange(int(fs0 * duration)) / fs0
    m0 = am * np.cos(2 * np.pi * fm * t0)
    tx0 = ac0 * m0 * np.cos(2 * np.pi * fc0 * t0)
    rng0 = np.random.default_rng(99)
    rx0, _, _ = add_awgn(tx0, 10.0, rng0)
    mixed0 = rx0 * 2 * np.cos(2 * np.pi * fc0 * t0)
    rec0 = lowpass(mixed0, fs0, 100.0) / ac0

    fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    ax[0].plot(t0, m0); ax[0].set_title("Reference message m(t)")
    ax[1].plot(t0, tx0); ax[1].set_title("DSB-SC transmitted signal")
    ax[2].plot(t0, rx0); ax[2].set_title("Received signal with AWGN")
    ax[3].plot(t0, m0, label="Original")
    ax[3].plot(t0, rec0, label="Recovered", alpha=0.8)
    ax[3].set_title("Coherent demodulation and LPF")
    ax[3].legend()
    for a in ax: a.grid(True, alpha=0.25)
    ax[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(GRAPHS / "02_presentation_reference_chain.png", dpi=180)
    plt.close(fig)

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError("Run 01_load_preprocess.py first.")
    d = np.load(DATA_FILE, allow_pickle=True)
    message = np.asarray(d["eeg"], dtype=float)
    fs = float(d["fs"])
    time = np.asarray(d["time"], dtype=float)
    message = message - np.mean(message)

    if FC + MESSAGE_HIGH_HZ >= fs / 2:
        raise ValueError(
            f"FC + message bandwidth = {FC + MESSAGE_HIGH_HZ} Hz must be below "
            f"Nyquist ({fs/2} Hz). Reduce carrier or message bandwidth."
        )

    tx = dsbsc_transmit(message, time)
    rng = np.random.default_rng(42)
    rx_awgn, awgn, actual_snr = add_awgn(tx, TARGET_SNR_DB, rng)

    interference = INTERFERENCE_AMPLITUDE * np.cos(
        2 * np.pi * INTERFERENCE_FREQUENCY_HZ * time
        + np.deg2rad(INTERFERENCE_PHASE_DEG)
    )
    # Keep AWGN and sinusoidal interference as separately inspectable components.
    received = tx + awgn + interference

    ideal, _ = receive_dsbsc(received, time, fs, FC, 0.0, 0.0)
    leading, _ = receive_dsbsc(received, time, fs, FC, +RECEIVER_PHASE_ERROR_DEG, 0.0)
    lagging, _ = receive_dsbsc(received, time, fs, FC, -RECEIVER_PHASE_ERROR_DEG, 0.0)
    freq_mismatch, _ = receive_dsbsc(received, time, fs, FC, 0.0, RECEIVER_FREQUENCY_ERROR_HZ)
    combined, _ = receive_dsbsc(
        received, time, fs, FC, +RECEIVER_PHASE_ERROR_DEG, RECEIVER_FREQUENCY_ERROR_HZ
    )
    # Controlled correction baseline: injected errors are known to the simulator.
    corrected, _ = receive_dsbsc(received, time, fs, FC, 0.0, 0.0)

    # Plot signal components and channel
    nshow = min(len(time), int(fs * 2))
    fig, ax = plt.subplots(5, 1, figsize=(12, 11), sharex=True)
    ax[0].plot(time[:nshow], message[:nshow]); ax[0].set_title("Preprocessed EEG message")
    ax[1].plot(time[:nshow], tx[:nshow]); ax[1].set_title("DSB-SC transmitted signal")
    ax[2].plot(time[:nshow], awgn[:nshow]); ax[2].set_title("AWGN (random Gaussian noise)")
    ax[3].plot(time[:nshow], interference[:nshow]); ax[3].set_title(
        f"Sinusoidal interference: {INTERFERENCE_FREQUENCY_HZ:g} Hz, "
        f"phase {INTERFERENCE_PHASE_DEG:g}°"
    )
    ax[4].plot(time[:nshow], received[:nshow]); ax[4].set_title("Received = DSB-SC + AWGN + sinusoidal interference")
    ax[-1].set_xlabel("Time (s)")
    for a in ax: a.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(GRAPHS / "02_channel_components.png", dpi=180); plt.show()

    # Leading and lagging comparison
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(time[:nshow], message[:nshow], label="Original EEG")
    ax.plot(time[:nshow], ideal[:nshow], label="Synchronized LO", alpha=0.8)
    ax.plot(time[:nshow], leading[:nshow], label=f"Leading +{RECEIVER_PHASE_ERROR_DEG:g}°", alpha=0.8)
    ax.plot(time[:nshow], lagging[:nshow], label=f"Lagging -{RECEIVER_PHASE_ERROR_DEG:g}°", alpha=0.8)
    ax.set_title("DSB-SC receiver phase lead/lag")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (µV)")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(GRAPHS / "03_leading_lagging.png", dpi=180); plt.show()

    # Frequency mismatch comparison
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(time[:nshow], message[:nshow], label="Original EEG")
    ax.plot(time[:nshow], ideal[:nshow], label="Synchronized receiver", alpha=0.8)
    ax.plot(time[:nshow], freq_mismatch[:nshow], label="Frequency offset", alpha=0.8)
    ax.plot(time[:nshow], combined[:nshow], label="Frequency + phase offset", alpha=0.8)
    ax.set_title("Receiver frequency and phase mismatch")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (µV)")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(GRAPHS / "04_receiver_mismatch.png", dpi=180); plt.show()

    # Phase sweep
    phases = np.array([-90, -60, -45, -30, -15, 0, 15, 30, 45, 60, 90], dtype=float)
    phase_rmse = []
    for p in phases:
        y, _ = receive_dsbsc(received, time, fs, FC, p, 0.0)
        phase_rmse.append(rmse(message, gain_align_for_evaluation(message, y)))
    plt.figure(figsize=(9, 5)); plt.plot(phases, phase_rmse, marker="o")
    plt.title("Phase offset vs reference RMSE")
    plt.xlabel("Receiver phase offset (degrees)"); plt.ylabel("RMSE (µV)")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(GRAPHS / "05_phase_offset_rmse.png", dpi=180); plt.show()

    # Frequency sweep
    offsets = np.array([-5, -3, -2, -1, 0, 1, 2, 3, 5], dtype=float)
    freq_rmse = []
    for df in offsets:
        y, _ = receive_dsbsc(received, time, fs, FC, 0.0, df)
        freq_rmse.append(rmse(message, gain_align_for_evaluation(message, y)))
    plt.figure(figsize=(9, 5)); plt.plot(offsets, freq_rmse, marker="o")
    plt.title("Carrier frequency offset vs reference RMSE")
    plt.xlabel("Receiver frequency offset Δf (Hz)"); plt.ylabel("RMSE (µV)")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(GRAPHS / "06_frequency_offset_rmse.png", dpi=180); plt.show()

    # Channel SNR sweep (AWGN only for this graph)
    snrs = [-5, 0, 5, 8, 10, 15, 20, 25]
    snr_rmse = []
    for snr in snrs:
        rx_n, _, _ = add_awgn(tx, snr, np.random.default_rng(500 + snr))
        y, _ = receive_dsbsc(rx_n, time, fs, FC, 0.0, 0.0)
        snr_rmse.append(rmse(message, gain_align_for_evaluation(message, y)))
    plt.figure(figsize=(9, 5)); plt.plot(snrs, snr_rmse, marker="o")
    plt.title("AWGN channel SNR vs reconstruction RMSE")
    plt.xlabel("Target input SNR (dB)"); plt.ylabel("Reference RMSE (µV)")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(GRAPHS / "07_snr_vs_rmse.png", dpi=180); plt.show()

    # Spectra
    for signal, title, filename in [
        (tx, "DSB-SC transmitted spectrum", "08_transmitted_spectrum.png"),
        (received, "Received spectrum", "09_received_spectrum.png"),
    ]:
        f = rfftfreq(len(signal), d=1/fs)
        spec = np.abs(rfft(signal))
        plt.figure(figsize=(10, 5)); plt.plot(f, spec)
        plt.title(title); plt.xlabel("Frequency (Hz)"); plt.ylabel("Magnitude")
        plt.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(GRAPHS / filename, dpi=180); plt.show()

    rows = []
    for name, sig in [
        ("Ideal", ideal), ("Leading", leading), ("Lagging", lagging),
        ("Frequency mismatch", freq_mismatch), ("Combined mismatch", combined),
        ("Correction baseline (known offsets)", corrected),
    ]:
        aligned = gain_align_for_evaluation(message, sig)
        rows.append({
            "condition": name,
            "reference_rmse_uv": rmse(message, aligned),
            "reference_reconstruction_snr_db": reconstruction_snr(message, aligned),
        })
    pd.DataFrame(rows).to_csv(RESULTS / "dsbsc_receiver_metrics.csv", index=False)
    np.savez(
        RESULTS / "dsbsc_signals.npz",
        fs=fs, time=time, message=message, transmitted=tx,
        received=received, awgn=awgn, interference=interference,
        ideal_recovered=ideal, leading_recovered=leading,
        lagging_recovered=lagging, frequency_mismatch_recovered=freq_mismatch,
        combined_mismatch_recovered=combined, corrected_recovered=corrected,
        target_snr_db=TARGET_SNR_DB, measured_awgn_snr_db=actual_snr,
        carrier_hz=FC,
    )
    presentation_reference_demo()

    print("\nDSB-SC experiment complete")
    print("EEG sample rate:", fs, "Hz")
    print("Carrier frequency:", FC, "Hz")
    print("Target AWGN SNR:", TARGET_SNR_DB, "dB")
    print("Measured AWGN SNR:", round(actual_snr, 2), "dB")
    print("Interference frequency:", INTERFERENCE_FREQUENCY_HZ, "Hz")
    print("Saved plots to:", GRAPHS)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == "__main__":
    main()
