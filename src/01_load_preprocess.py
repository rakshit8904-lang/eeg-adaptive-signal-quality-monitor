import numpy as np
import mne
from scipy.signal import butter, sosfiltfilt
from common import DATA_EDF, RESULTS, GRAPHS, WINDOW_SECONDS, save_json, plot_signal

def find_edf_files():
    files = sorted(DATA_EDF.glob("*.edf"))
    if not files:
        raise FileNotFoundError(
            f"No EDF files found in {DATA_EDF}. Copy your EDF recordings into data/eeg_dataset/edf/."
        )
    return files

def load_recording(path):
    raw = mne.io.read_raw_edf(path, preload=True, encoding="latin1", verbose="ERROR")
    fs = float(raw.info["sfreq"])
    # Prefer EEG channels; EDFs sometimes use different channel naming conventions.
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    if len(eeg_picks):
        pick = int(eeg_picks[0])
    else:
        # Fall back to the first non-stimulus channel.
        candidates = [i for i, ch in enumerate(raw.info["chs"])
                      if ch.get("kind") != mne.io.constants.FIFF.FIFFV_STIM_CH]
        if not candidates:
            raise ValueError(f"No usable channels in {path.name}")
        pick = candidates[0]
    signal = raw.get_data(picks=[pick])[0].astype(float)
    channel_name = raw.ch_names[pick]
    # Convert volts to microvolts for interpretable plots/features.
    signal_uv = signal * 1e6
    # EEG preprocessing: 1–30 Hz band-pass. Clamp high cutoff below Nyquist.
    high = min(30.0, fs * 0.45)
    low = min(1.0, high * 0.25)
    sos = butter(4, [low, high], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, signal_uv)
    filtered -= np.mean(filtered)
    win_len = int(round(WINDOW_SECONDS * fs))
    n_windows = len(filtered) // win_len
    if n_windows < 1:
        raise ValueError(f"{path.name} is too short for a {WINDOW_SECONDS}s window")
    windows = filtered[:n_windows * win_len].reshape(n_windows, win_len)
    return fs, channel_name, windows, len(filtered)/fs

def main():
    recordings = []
    metadata = []
    fs_ref = None
    for path in find_edf_files():
        fs, channel, windows, duration = load_recording(path)
        if fs_ref is None:
            fs_ref = fs
        elif abs(fs - fs_ref) > 1e-9:
            raise ValueError("All recordings must have the same sampling rate for this prototype.")
        recordings.append(windows)
        metadata.append({"file": path.name, "channel": channel,
                         "sampling_frequency_hz": fs, "duration_seconds": duration,
                         "windows": int(len(windows))})
        print(f"Loaded {path.name}: channel={channel}, fs={fs:g} Hz, windows={len(windows)}")
    # Keep only same-length windows; all recordings are segmented to a common duration.
    nwin = min(len(w) for w in recordings)
    windows = np.stack([w[:nwin] for w in recordings], axis=0)
    np.savez_compressed(RESULTS / "01_preprocessed.npz",
                        windows=windows, fs=np.array(fs_ref),
                        recording_names=np.array([m["file"] for m in metadata]),
                        channel_names=np.array([m["channel"] for m in metadata]))
    save_json(RESULTS / "01_preprocessing_summary.json",
              {"recordings": metadata, "common_windows_per_recording": int(nwin),
               "window_seconds": WINDOW_SECONDS, "signal_units": "microvolts",
               "filter_hz": [1.0, min(30.0, fs_ref*0.45)]})
    plot_signal(GRAPHS / "01_preprocessed_eeg.png",
                {"recording_1": windows[0, 0], "recording_2": windows[min(1,len(windows)-1), 0]},
                "Preprocessed EEG — first window", fs_ref)
    print("Saved preprocessing outputs.")
    return windows, fs_ref

if __name__ == "__main__":
    main()
