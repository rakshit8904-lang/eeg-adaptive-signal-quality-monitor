import numpy as np
from scipy.stats import pearsonr

def metrics(reference,estimate):
 a=np.asarray(reference,float).ravel(); b=np.asarray(estimate,float).ravel()
 n=min(len(a),len(b)); a=a[:n];b=b[:n]
 if n==0: raise ValueError('Cannot evaluate empty signals')
 e=a-b; rmse=float(np.sqrt(np.mean(e**2))); mae=float(np.mean(np.abs(e)))
 corr=float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else 0.0
 snr=float(10*np.log10((np.mean(a*a)+1e-30)/(np.mean(e*e)+1e-30)))
 return {'samples_compared':n,'rmse':rmse,'mae':mae,'pearson_correlation':corr,'reference_based_output_snr_db':snr}

def least_squares_gain(reference,estimate):
 """Offline reference-assisted scalar gain benchmark: argmin_g ||ref - g*estimate||^2."""
 a=np.asarray(reference,float); b=np.asarray(estimate,float); den=float(np.dot(b,b))
 if den<=1e-30:return 0.0
 return float(np.dot(a,b)/den)
