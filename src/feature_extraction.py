import numpy as np
from scipy.signal import welch
from scipy.stats import skew,kurtosis
FEATURES=['mean','std','rms','peak_to_peak','variance','skewness','kurtosis','zero_crossing_rate','dominant_frequency_hz','spectral_centroid_hz','spectral_entropy','delta_power','theta_power','alpha_power','beta_power','gamma_power']
def extract_features(x,fs):
 x=np.asarray(x,float).ravel()
 if len(x)<4 or not np.isfinite(x).all(): raise ValueError('Feature window must have >=4 finite samples')
 xc=x-np.mean(x); f,p=welch(xc,fs=fs,nperseg=min(len(x),max(4,min(256,len(x)))))
 p=np.maximum(p,0); total=float(np.sum(p)+1e-30); probs=p/total
 def bp(a,b):
  mask=(f>=a)&(f<b)
  return float(np.trapezoid(p[mask],f[mask])) if mask.sum()>1 else 0.0
 std=float(np.std(x)); cross=float(np.mean(np.diff(np.signbit(xc))))
 return {'mean':float(np.mean(x)),'std':std,'rms':float(np.sqrt(np.mean(x*x))),'peak_to_peak':float(np.ptp(x)), 'variance':float(np.var(x)),
 'skewness':float(skew(xc)) if std>1e-12 else 0.0,'kurtosis':float(kurtosis(xc)) if std>1e-12 else 0.0,'zero_crossing_rate':cross,
 'dominant_frequency_hz':float(f[np.argmax(p[1:])+1]) if len(p)>1 else 0.0,'spectral_centroid_hz':float(np.sum(f*p)/total),
 'spectral_entropy':float(-np.sum(probs*np.log2(probs+1e-30))/np.log2(max(2,len(probs)))),
 'delta_power':bp(1,4),'theta_power':bp(4,8),'alpha_power':bp(8,13),'beta_power':bp(13,30),'gamma_power':bp(30,min(45,fs/2))}
