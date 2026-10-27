from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results"
GRAPHS = ROOT / "outputs" / "graphs"
DATA_EDF = ROOT / "data" / "eeg_dataset" / "edf"

for folder in (RESULTS, GRAPHS, DATA_EDF):
    folder.mkdir(parents=True, exist_ok=True)

# Keep the carrier below Nyquist and its sidebands below Nyquist.
FC = 40.0
CARRIER_AMPLITUDE = 1.0
WINDOW_SECONDS = 2.0
INTERFERENCE_OFFSET_HZ = 15.0
INTERFERENCE_AMPLITUDE = 0.20
INTERFERENCE_PHASE_DEG = 40.0
RX_FREQUENCY_ERROR_HZ = 1.0
RX_PHASE_ERROR_DEG = 30.0
PILOT_HZ = 6.0
PILOT_AMPLITUDE = 0.5
SNR_POOR_DB = 8.0
SNR_GOOD_DB = 15.0

def save_json(path, data):
    def convert(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, Path): return str(obj)
        return str(obj)
    Path(path).write_text(json.dumps(data, indent=2, default=convert), encoding="utf-8")

def snr_db(reference, estimate):
    reference = np.asarray(reference, dtype=float)
    estimate = np.asarray(estimate, dtype=float)
    n = min(reference.size, estimate.size)
    if n == 0:
        return float("nan")
    reference, estimate = reference[:n], estimate[:n]
    signal_power = np.mean(reference ** 2)
    error_power = np.mean((reference - estimate) ** 2)
    if error_power <= 1e-15:
        return 120.0
    if signal_power <= 1e-15:
        return -120.0
    return float(10 * np.log10(signal_power / error_power))

def rmse(reference, estimate):
    n = min(len(reference), len(estimate))
    return float(np.sqrt(np.mean((np.asarray(reference)[:n] - np.asarray(estimate)[:n]) ** 2)))

def quality_label(snr):
    if snr < SNR_POOR_DB:
        return "POOR"
    if snr < SNR_GOOD_DB:
        return "MODERATE"
    return "GOOD"

def plot_signal(path, signals, title, fs, seconds=2.0):
    plt.figure(figsize=(11, 4.5))
    n = min(len(v) for v in signals.values())
    nshow = min(n, int(seconds * fs))
    t = np.arange(nshow) / fs
    for name, values in signals.items():
        plt.plot(t, np.asarray(values)[:nshow], label=name, linewidth=1)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (a.u.)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

def plot_spectrum(path, signals, title, fs):
    plt.figure(figsize=(11, 4.5))
    for name, values in signals.items():
        x = np.asarray(values, dtype=float)
        x = x - np.mean(x)
        win = np.hanning(len(x))
        spec = np.abs(np.fft.rfft(x * win))
        freq = np.fft.rfftfreq(len(x), 1/fs)
        if spec.max() > 0:
            spec = spec / spec.max()
        plt.plot(freq, spec, label=name, linewidth=1)
    plt.xlim(0, fs/2)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Normalized magnitude")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
