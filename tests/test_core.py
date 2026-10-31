import numpy as np, pytest
from src.modulation import dsb_sc
from src.demodulation import coherent_demodulate
from src.pde_smoothing import diffuse
from src.feature_extraction import extract_features
from src.labeling import label_sir
from src.synchronization import make_pilot_preamble,estimate_offset_from_pilot_beat
from src.markov_tracking import transition_matrix

def test_dsbsc_and_demod():
 fs=512.;t=np.arange(4096)/fs;x=np.sin(2*np.pi*10*t);_,tx=dsb_sc(x,fs,100.);y=coherent_demodulate(tx,fs,100.,35.);assert np.corrcoef(x[100:-100],y[100:-100])[0,1]>.95

def test_pde_stability():
 x=np.array([0.,1.,0.]);assert len(diffuse(x,.2,3))==3
 with pytest.raises(ValueError):diffuse(x,.6,1)

def test_features_finite():
 f=extract_features(np.sin(2*np.pi*10*np.arange(1024)/512),512);assert all(np.isfinite(v) for v in f.values())

def test_label_boundaries():
 assert label_sir(10)=='GOOD';assert label_sir(9.99)=='MODERATE';assert label_sir(0)=='MODERATE';assert label_sir(-0.01)=='POOR'

def test_pilot_estimator():
 fs=512.;df=.7;ph=np.deg2rad(25);t=np.arange(1024)/fs;x=np.exp(-1j*(2*np.pi*df*t+ph));fhat,phat,_=estimate_offset_from_pilot_beat(x,fs);assert abs(fhat-df)<.02;assert abs(np.angle(np.exp(1j*(phat-ph))))<.05

def test_markov_rows_sum_one():
 m,c=transition_matrix(['GOOD','GOOD','POOR','MODERATE']);assert np.allclose(m.sum(axis=1),1)

def test_three_interferers_are_recorded():
    from src.channel import apply_channel
    fs=512.;t=np.arange(1024)/fs;x=np.sin(2*np.pi*100*t)
    tones=[{'frequency_hz':170.,'amplitude':.2,'phase_rad':0.1},{'frequency_hz':205.,'amplitude':.1,'phase_rad':-.2},{'frequency_hz':230.,'amplitude':.15,'phase_rad':.4}]
    rx,interference,noise,params=apply_channel(x,fs,tones,seed=7)
    assert len(params)==3 and np.allclose(rx,x+interference) and np.allclose(noise,0)

def test_reference_assisted_gain_recovers_scale():
    from src.evaluation import least_squares_gain
    x=np.linspace(-1,1,100); y=0.5*x
    assert abs(least_squares_gain(x,y)-2.0)<1e-12

def test_preprocessing_valid_and_bandlimited():
    from src.preprocessing import preprocess
    fs=160.;t=np.arange(1600)/fs;x=np.sin(2*np.pi*10*t)+0.2*np.sin(2*np.pi*50*t)
    raw,clean,newfs,meta=preprocess(x,fs,512.,(1.,30.))
    assert len(raw)==len(clean) and newfs==512. and np.isfinite(clean).all()
    assert meta['bandpass_hz']==[1.,30.]
