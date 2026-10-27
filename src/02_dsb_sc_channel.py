import numpy as np
from common import RESULTS, GRAPHS, FC, CARRIER_AMPLITUDE, INTERFERENCE_OFFSET_HZ, INTERFERENCE_AMPLITUDE, INTERFERENCE_PHASE_DEG, plot_signal, plot_spectrum, save_json

def main():
    d = np.load(RESULTS / "01_preprocessed.npz", allow_pickle=True)
    eeg = d["windows"].astype(float)   # recording x window x samples
    fs = float(d["fs"])
    if FC + 30.0 >= fs/2:
        raise ValueError("Carrier plus EEG bandwidth must be below Nyquist. Adjust FC or sampling rate.")
    n = eeg.shape[-1]
    t = np.arange(n) / fs
    carrier = CARRIER_AMPLITUDE * np.cos(2*np.pi*FC*t)
    modulated = eeg * carrier[None, None, :]
    # Put interference near the carrier so coherent mixing translates it into baseband.
    interference_hz = FC + INTERFERENCE_OFFSET_HZ
    if interference_hz >= fs/2:
        raise ValueError("Interference frequency must be below Nyquist.")
    rng = np.random.default_rng(2026)
    phases = rng.uniform(-np.pi, np.pi, size=eeg.shape[:2])
    amps = rng.uniform(0.08, 0.30, size=eeg.shape[:2])
    interferer = amps[..., None] * np.cos(2*np.pi*interference_hz*t + phases[..., None])
    received = modulated + interferer
    np.savez_compressed(RESULTS / "02_channel.npz", clean=eeg, modulated=modulated,
                        received=received, fs=np.array(fs), t=t,
                        interference_hz=np.array(interference_hz),
                        interference_amplitude=amps, interference_phase_rad=phases)
    plot_signal(GRAPHS / "02_modulation_channel.png",
                {"EEG message": eeg[0,0], "DSB-SC": modulated[0,0], "received": received[0,0]},
                "DSB-SC and deterministic sinusoidal interference", fs)
    plot_spectrum(GRAPHS / "02_channel_spectrum.png",
                  {"message": eeg[0,0], "modulated": modulated[0,0], "received": received[0,0]},
                  "Spectrum before and after the channel", fs)
    save_json(RESULTS / "02_channel_summary.json", {
        "carrier_hz": FC, "carrier_amplitude": CARRIER_AMPLITUDE,
        "interference_type": "deterministic sinusoid; no AWGN",
        "interference_frequency_hz": interference_hz,
        "interference_amplitude_range": [float(amps.min()), float(amps.max())],
        "interference_phase_randomized_per_window": True,
        "note": "Interference is placed near the carrier so it is translated toward baseband by coherent detection."
    })
    print(f"DSB-SC complete. Carrier={FC:g} Hz, interference={interference_hz:g} Hz.")
if __name__ == "__main__":
    main()
