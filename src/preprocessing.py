import numpy as np
from scipy.signal import butter,sosfiltfilt,resample_poly,detrend
from fractions import Fraction

def preprocess(x, fs, target_fs, band=(1.,30.), input_scale_to_uv=1e6, amplitude_units="microvolts"):
 x=np.asarray(x,dtype=float).ravel()
 if len(x)<16: raise ValueError('Recording too short for robust preprocessing')
 finite=np.isfinite(x)
 if not finite.any(): raise ValueError('EEG has no finite samples')
 if not finite.all():
  ix=np.arange(len(x)); x=x.copy(); x[~finite]=np.interp(ix[~finite],ix[finite],x[finite])
 x=detrend(x,type='constant')
 if abs(fs-target_fs)>1e-9:
  ratio=Fraction(target_fs/fs).limit_denominator(1000); x=resample_poly(x,ratio.numerator,ratio.denominator); fs=float(target_fs)
 raw_resampled=x.copy()
 lo,hi=band
 if hi>=fs/2: raise ValueError(f'Bandpass high cutoff {hi} Hz must be below Nyquist {fs/2} Hz')
 sos=butter(4,[lo,hi],btype='bandpass',fs=fs,output='sos')
 try: clean=sosfiltfilt(sos,x)
 except ValueError as e: raise ValueError('Signal too short for zero-phase bandpass filtering') from e
 # Scale according to source format. EDF is in volts by default; CSV scale is explicit in config.
 scale=float(input_scale_to_uv)
 return raw_resampled*scale,clean*scale,float(fs),{'bandpass_hz':[lo,hi],'amplitude_units':amplitude_units,'input_scale_to_microvolts':scale,'resampling_target_hz':target_fs,'invalid_samples_interpolated':int((~finite).sum())}
