import numpy as np
from scipy.signal import butter, sosfiltfilt
from common import RESULTS, GRAPHS, FC, RX_FREQUENCY_ERROR_HZ, RX_PHASE_ERROR_DEG, rmse, snr_db, plot_signal, save_json

def demodulate(received, fs, lo_hz, phase_rad):
    n = received.shape[-1]
    t = np.arange(n) / fs
    lo = 2*np.cos(2*np.pi*lo_hz*t + phase_rad)
    mixed = received * lo
    # Baseband EEG is 1–30 Hz; low-pass at 30 Hz, safely below Nyquist.
    sos = butter(6, min(30.0, fs*0.40), btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, mixed, axis=-1)

def main():
    d = np.load(RESULTS / "02_channel.npz", allow_pickle=True)
    clean, received, fs = d["clean"], d["received"], float(d["fs"])
    ideal = demodulate(received, fs, FC, 0.0)
    impaired = demodulate(received, fs, FC + RX_FREQUENCY_ERROR_HZ,
                          np.deg2rad(RX_PHASE_ERROR_DEG))
    # Also process clean modulated signal as a channel reference for comparison.
    ideal_clean = demodulate(d["modulated"], fs, FC, 0.0)
    np.savez_compressed(RESULTS / "03_receiver.npz", clean=clean, received=received,
                        ideal=ideal, impaired=impaired, ideal_clean=ideal_clean, fs=np.array(fs))
    metrics = {}
    for name, arr in (("ideal_LO", ideal), ("impaired_LO", impaired)):
        metrics[name] = {"rmse_mean": float(np.mean([rmse(clean[i,j], arr[i,j]) for i in range(clean.shape[0]) for j in range(clean.shape[1])])),
                         "snr_mean_db": float(np.mean([snr_db(clean[i,j], arr[i,j]) for i in range(clean.shape[0]) for j in range(clean.shape[1])]))}
    save_json(RESULTS / "03_receiver_metrics.json", metrics)
    plot_signal(GRAPHS / "03_receiver_comparison.png",
                {"clean EEG": clean[0,0], "ideal LO": ideal[0,0], "impaired LO": impaired[0,0]},
                "Coherent receiver comparison", fs)
    print("Receiver metrics:")
    print(metrics)
if __name__ == "__main__":
    main()
