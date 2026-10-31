import numpy as np
from scipy.signal import butter,sosfiltfilt

def coherent_demodulate(rx,fs,fc,cutoff_hz=30.0,frequency_offset_hz=0.0,phase_offset_rad=0.0):
 rx=np.asarray(rx,float); t=np.arange(len(rx))/fs
 mixed=2*rx*np.cos(2*np.pi*(fc+frequency_offset_hz)*t+phase_offset_rad)
 if cutoff_hz>=fs/2: raise ValueError('LPF cutoff must be below Nyquist')
 sos=butter(6,cutoff_hz,btype='lowpass',fs=fs,output='sos')
 return sosfiltfilt(sos,mixed)
