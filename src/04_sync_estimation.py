import numpy as np
from scipy.signal import butter, sosfiltfilt
from common import RESULTS, GRAPHS, FC, CARRIER_AMPLITUDE, PILOT_HZ, PILOT_AMPLITUDE, RX_FREQUENCY_ERROR_HZ, RX_PHASE_ERROR_DEG, rmse, snr_db, plot_signal, save_json

def demodulate(received, fs, lo_hz, phase_rad):
    t = np.arange(received.shape[-1]) / fs
    mixed = received * (2*np.cos(2*np.pi*lo_hz*t + phase_rad))
    sos = butter(6, min(30.0, fs*0.40), btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, mixed, axis=-1)

def estimate_from_pilot(fs):
    # A dedicated known pilot-only calibration burst; no unknown EEG payload in this interval.
    duration = 2.0
    n = int(round(duration*fs))
    t = np.arange(n)/fs
    pilot = PILOT_AMPLITUDE*np.cos(2*np.pi*PILOT_HZ*t)
    tx = CARRIER_AMPLITUDE*pilot*np.cos(2*np.pi*FC*t)
    fi = FC + 15.0
    # Deterministic interference for calibration, with known frequency but unknown coefficients.
    r = tx + 0.20*np.cos(2*np.pi*fi*t + np.deg2rad(40))
    best = None
    # Search frequency and phase. Linear least squares estimates the pilot gain and interference coefficients.
    freqs = np.arange(FC-2.0, FC+2.0001, 0.05)
    phases = np.deg2rad(np.arange(-180.0, 180.0, 5.0))
    for f in freqs:
        for ph in phases:
            template = pilot*np.cos(2*np.pi*f*t + ph)
            X = np.column_stack([template, np.cos(2*np.pi*fi*t),
                                 np.sin(2*np.pi*fi*t), np.ones(n)])
            coef, *_ = np.linalg.lstsq(X, r, rcond=None)
            residual = r - X@coef
            mse = float(np.mean(residual**2))
            if best is None or mse < best[0]:
                best = (mse, f, ph, coef)
        mse, frequency_hz, phase_rad, coefficients = best
    gain = float(coefficients[0])

    # Resolve negative gain / 180-degree phase ambiguity
    if gain < 0:
        gain = -gain
        phase_rad += np.pi

    # Wrap phase into [-pi, pi)
    phase_rad = (phase_rad + np.pi) % (2 * np.pi) - np.pi

    return {
        "mse": float(mse),
        "frequency_hz": float(frequency_hz),
        "phase_rad": float(phase_rad),
        "phase_deg": float(np.rad2deg(phase_rad)),
        "gain": gain
    }
def main():
    d = np.load(RESULTS / "03_receiver.npz", allow_pickle=True)
    clean, received, fs = d["clean"], d["received"], float(d["fs"])
    estimate = estimate_from_pilot(fs)
    corrected = demodulate(received, fs, estimate["frequency_hz"], estimate["phase_rad"])
    # The same simulated receiver impairment used in stage 03 is evaluated before correction.
    impaired = d["impaired"]
    metrics = {}
    for name, arr in (("impaired_LO", impaired), ("pilot_corrected_LO", corrected)):
        rmses, snrs = [], []
        for i in range(clean.shape[0]):
            for j in range(clean.shape[1]):
                rmses.append(rmse(clean[i,j], arr[i,j]))
                snrs.append(snr_db(clean[i,j], arr[i,j]))
        metrics[name] = {"rmse_mean": float(np.mean(rmses)), "snr_mean_db": float(np.mean(snrs))}
    summary = {"pilot_estimate": estimate, "receiver_metrics": metrics,
               "injected_frequency_error_hz": RX_FREQUENCY_ERROR_HZ,
               "injected_phase_error_deg": RX_PHASE_ERROR_DEG,
               "caveat": "Pilot is a known dedicated calibration burst in this simulation; not hardware validation."}
    np.savez_compressed(RESULTS / "04_synchronized.npz", clean=clean, received=received,
                        impaired=impaired, corrected=corrected, fs=np.array(fs),
                        estimated_frequency_hz=np.array(estimate["frequency_hz"]),
                        estimated_phase_rad=np.array(estimate["phase_rad"]))
    save_json(RESULTS / "04_sync_summary.json", summary)
    plot_signal(GRAPHS / "04_sync_comparison.png",
                {"clean EEG": clean[0,0], "impaired receiver": impaired[0,0], "pilot corrected": corrected[0,0]},
                "Receiver synchronization before and after correction", fs)
    print("Pilot estimate:", estimate)
    print("Synchronization metrics:", metrics)
if __name__ == "__main__":
    main()
