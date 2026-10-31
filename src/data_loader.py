from pathlib import Path
import numpy as np
import pandas as pd

def load_csv_channel(path, channel_name, source_fs_hz, scale_to_microvolts=1.0):
    path = Path(path)
    if source_fs_hz is None or float(source_fs_hz) <= 0:
        raise ValueError("CSV source sampling rate must be configured explicitly in config/default_config.json")
    frame = pd.read_csv(path)
    if channel_name not in frame.columns:
        raise ValueError(f"Channel {channel_name!r} not found in {path.name}. Available: {list(frame.columns)}")
    x = pd.to_numeric(frame[channel_name], errors="coerce").to_numpy(dtype=float)
    if np.isfinite(x).sum() < 16:
        raise ValueError(f"{path.name}/{channel_name}: insufficient finite EEG samples")
    x = x * float(scale_to_microvolts)
    subject_match = __import__('re').search(r"s(\d+)", path.stem, flags=__import__('re').I)
    subject = f"S{subject_match.group(1)}" if subject_match else path.stem
    meta = {
        'file': path.name, 'channel': channel_name, 'subject': subject,
        'source_sampling_rate_hz': float(source_fs_hz),
        'samples': int(len(x)), 'duration_seconds': float(len(x)/float(source_fs_hz)),
        'amplitude_units': 'dataset_units_unverified',
        'scale_to_microvolts': float(scale_to_microvolts)
    }
    return x, float(source_fs_hz), meta

def load_edf(path, channel_name=None):
    try: import mne
    except ImportError as e: raise RuntimeError('EDF loading requires MNE.') from e
    path=Path(path)
    raw=mne.io.read_raw_edf(path,preload=True,verbose='ERROR')
    eeg_picks=mne.pick_types(raw.info,eeg=True,exclude=[])
    if channel_name:
        if channel_name not in raw.ch_names: raise ValueError(f'Channel {channel_name!r} not found. Available: {raw.ch_names}')
        idx=raw.ch_names.index(channel_name)
    elif len(eeg_picks): idx=int(eeg_picks[0])
    else: idx=0
    name=raw.ch_names[idx]; fs=float(raw.info['sfreq']); x=raw.get_data(picks=[idx])[0].astype(float)
    return x,fs,{'file':path.name,'channel':name,'subject':path.stem,'source_sampling_rate_hz':fs,'duration_seconds':len(x)/fs,'units':'volts (MNE SI units)'}
