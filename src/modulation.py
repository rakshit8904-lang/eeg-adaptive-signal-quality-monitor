import numpy as np

def carrier(t,fc,amplitude=1.0,phase=0.0): return amplitude*np.cos(2*np.pi*fc*np.asarray(t)+phase)
def dsb_sc(message,fs,fc,amplitude=1.0):
 x=np.asarray(message,float); t=np.arange(len(x))/fs
 return t, amplitude*x*np.cos(2*np.pi*fc*t)
