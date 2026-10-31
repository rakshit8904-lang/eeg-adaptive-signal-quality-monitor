import numpy as np

def apply_channel(tx, fs, interferers=None, seed=0):
    """Add configured deterministic sinusoidal interferers; no AWGN is used."""
    tx = np.asarray(tx, dtype=float)
    t = np.arange(len(tx)) / fs
    components, params = [], []
    for item in (interferers or []):
        f = float(item['frequency_hz']); a = float(item['amplitude'])
        ph = float(item.get('phase_rad', 0.0))
        components.append(a * np.cos(2*np.pi*f*t + ph))
        params.append({'frequency_hz': f, 'amplitude': a, 'phase_rad': ph})
    interference = np.sum(components, axis=0) if components else np.zeros_like(tx)
    return tx + interference, interference, np.zeros_like(tx), params

def power(x): return float(np.mean(np.asarray(x, dtype=float)**2))
def sir_db(signal, interference):
    return float(10*np.log10((power(signal)+1e-30)/(power(interference)+1e-30)))
