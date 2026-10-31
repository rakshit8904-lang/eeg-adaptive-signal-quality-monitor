import numpy as np
from scipy.signal import butter,sosfiltfilt,hilbert

def make_pilot_preamble(fs,fc,duration,amplitude):
    n=max(64,int(round(fs*duration))); t=np.arange(n)/fs
    return t, amplitude*np.cos(2*np.pi*fc*t)

def estimate_offset_from_pilot_beat(pilot_beat,fs):
    """Estimate LO frequency/phase from complex I/Q pilot beat samples.

    The caller forms complex baseband using the received pilot and the receiver
    LO. The estimator uses only these measured samples, not injected metadata.
    With z(t) ~ exp(-j(2*pi*df*t + phase)), the minus sign is removed below.
    """
    z=np.asarray(pilot_beat).ravel(); n=len(z)
    if n<64: raise ValueError('Pilot preamble too short for synchronization estimation')
    t=np.arange(n)/fs
    phase=np.unwrap(np.angle(z))
    trim=max(8,int(0.18*n)); phase=phase[trim:-trim]; t=t[trim:-trim]
    slope,intercept=np.polyfit(t,phase,1)
    f_est=float(-slope/(2*np.pi))
    phase_est=float(np.angle(np.exp(-1j*intercept)))
    return f_est,phase_est,{'pilot_samples':n,'phase_fit_rad':float(intercept)}
