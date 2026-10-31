from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import welch

def plot_signals(out,stem,fs,signals,title):
 out=Path(out);out.mkdir(parents=True,exist_ok=True); n=min([len(v) for v in signals.values()]); t=np.arange(n)/fs
 fig,ax=plt.subplots(figsize=(11,4.5))
 for name,x in signals.items():ax.plot(t,np.asarray(x)[:n],label=name,lw=.9)
 ax.set(xlabel='Time (s)',ylabel='Amplitude (µV or simulation units)',title=title);ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/f'{stem}.png',dpi=160);plt.close(fig)
def plot_spectrum(out,stem,fs,signals,title):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);fig,ax=plt.subplots(figsize=(10,4.5))
 for name,x in signals.items():
  f,p=welch(np.asarray(x,float),fs=fs,nperseg=min(len(x),1024));ax.plot(f,10*np.log10(p+1e-30),label=name,lw=1)
 ax.set(xlabel='Frequency (Hz)',ylabel='PSD (dB/Hz)',title=title);ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/f'{stem}.png',dpi=160);plt.close(fig)
def plot_feature_difference(out,df,features):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 means=df.groupby('experiment')[features].mean(numeric_only=True)
 if len(means)<2:return
 std=df[features].std().replace(0,1); diff=(means.iloc[-1]-means.iloc[0])/std
 fig,ax=plt.subplots(figsize=(10,5));diff.sort_values().plot(kind='barh',ax=ax);ax.axvline(0,color='black',lw=.8);ax.set(title='Standardized feature difference: Experiment 2 minus Experiment 1',xlabel='Difference in feature means / pooled-scale approximation',ylabel='Receiver-side feature');fig.tight_layout();fig.savefig(out/'feature_standardized_difference.png',dpi=160);plt.close(fig)
def plot_confusion(out,name,cm,labels):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);fig,ax=plt.subplots(figsize=(5,4));im=ax.imshow(cm,cmap='Blues');ax.set_xticks(range(len(labels)),labels);ax.set_yticks(range(len(labels)),labels);ax.set_xlabel('Predicted');ax.set_ylabel('Actual');ax.set_title(name+' confusion matrix')
 for i in range(len(labels)):
  for j in range(len(labels)):ax.text(j,i,str(cm[i][j]),ha='center',va='center')
 fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/f'confusion_{name.lower()}.png',dpi=160);plt.close(fig)


def plot_window_trends(out, df):
    """Plot receiver-window amplitude and dominant frequency by experiment."""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    for col, ylabel, stem, title in [
        ('rms','Window RMS amplitude (dataset units)' ,'window_amplitude','Window-wise EEG amplitude'),
        ('dominant_frequency_hz','Dominant frequency (Hz)','window_dominant_frequency','Window-wise dominant frequency')]:
        fig,ax=plt.subplots(figsize=(10,4.5))
        for exp,g in df.groupby('experiment'):
            g=g.sort_values(['recording','window']).reset_index(drop=True)
            ax.plot(np.arange(len(g)),g[col],marker='.',lw=1,label=exp)
        ax.set(xlabel='Chronological window index (within concatenated recordings)',ylabel=ylabel,title=title)
        ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/f'{stem}.png',dpi=160);plt.close(fig)

def plot_model_comparison(out, results):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    names=[r['model'] for r in results]; vals=[r['accuracy'] for r in results]
    fig,ax=plt.subplots(figsize=(9,4.5)); bars=ax.bar(names,vals)
    ax.set_ylim(0,1);ax.set_ylabel('Held-out accuracy');ax.set_title('Classifier comparison (subject-wise holdout)')
    ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',alpha=.25)
    for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.015,f'{v:.2f}',ha='center',fontsize=8)
    fig.tight_layout();fig.savefig(out/'model_comparison.png',dpi=160);plt.close(fig)

def plot_sync_errors(out, df):
    """Show true vs estimated offsets and residual errors after correction."""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    required={'sync_true_frequency_offset_hz','sync_estimated_frequency_offset_hz',
              'sync_corrected_frequency_residual_hz','sync_true_phase_offset_deg',
              'sync_estimated_phase_offset_deg','sync_corrected_phase_residual_deg'}
    if df.empty or not required.issubset(df.columns): return
    df=df.reset_index(drop=True); x=np.arange(len(df))
    fig,axs=plt.subplots(2,2,figsize=(12,7))
    axs[0,0].plot(x,df['sync_true_frequency_offset_hz'],label='True offset',lw=1.2)
    axs[0,0].plot(x,df['sync_estimated_frequency_offset_hz'],'--',label='Estimated offset',lw=1.2)
    axs[0,0].set_title('Frequency-offset estimation'); axs[0,0].set_ylabel('Frequency (Hz)')
    axs[0,1].plot(x,df['sync_corrected_frequency_residual_hz'],marker='.',lw=1)
    axs[0,1].set_title('Frequency residual after correction'); axs[0,1].set_ylabel('Residual (Hz)')
    axs[1,0].plot(x,df['sync_true_phase_offset_deg'],label='True phase',lw=1.2)
    axs[1,0].plot(x,df['sync_estimated_phase_offset_deg'],'--',label='Estimated phase',lw=1.2)
    axs[1,0].set_title('Phase-offset estimation'); axs[1,0].set_ylabel('Phase (degrees)')
    axs[1,1].plot(x,df['sync_corrected_phase_residual_deg'],marker='.',lw=1)
    axs[1,1].set_title('Payload phase residual after correction'); axs[1,1].set_ylabel('Residual (degrees)')
    for ax in axs.ravel(): ax.set_xlabel('Experiment 1 window'); ax.grid(alpha=.25)
    axs[0,0].legend(fontsize=8); axs[1,0].legend(fontsize=8)
    fig.suptitle('Receiver frequency and phase estimation and correction')
    fig.tight_layout(); fig.savefig(out/'synchronization_errors.png',dpi=170); plt.close(fig)

def plot_ls_objective(out, reference, estimate, gain, stem='least_squares_gain_objective'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ref=np.asarray(reference,float).ravel(); est=np.asarray(estimate,float).ravel(); n=min(len(ref),len(est));ref=ref[:n];est=est[:n]
    span=max(1.0,abs(float(gain))*2); gs=np.linspace(float(gain)-span,float(gain)+span,301)
    objective=[float(np.sum((ref-g*est)**2)) for g in gs]
    fig,ax=plt.subplots(figsize=(8,4.5));ax.plot(gs,objective);ax.axvline(gain,ls='--',label=f'LS optimum = {gain:.4g}')
    ax.set(xlabel='Gain g',ylabel='J(g) = Σ(reference − g × estimate)²',title='Convex least-squares gain objective (offline reference-assisted)')
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/f'{stem}.png',dpi=160);plt.close(fig)

def plot_pde_fourier(out, before, after, fs, r, steps, stem='pde_fourier_analysis'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    x=np.asarray(before,float); y=np.asarray(after,float); n=min(len(x),len(y));x=x[:n];y=y[:n]
    f=np.fft.rfftfreq(n,1/fs); h=(1-4*r*np.sin(np.pi*f/fs)**2)**int(steps)
    fig,axs=plt.subplots(2,1,figsize=(10,6))
    axs[0].plot(f,20*np.log10(np.abs(h)+1e-12));axs[0].set_ylabel('Theoretical |H(f)| (dB)');axs[0].set_title('Discrete PDE diffusion frequency response');axs[0].grid(alpha=.25)
    axs[1].plot(f,20*np.log10(np.abs(np.fft.rfft(x))+1e-12),label='Before PDE')
    axs[1].plot(f,20*np.log10(np.abs(np.fft.rfft(y))+1e-12),label='After PDE');axs[1].set(xlabel='Frequency (Hz)',ylabel='Magnitude (dB)',title='Fourier-domain signal comparison');axs[1].grid(alpha=.25);axs[1].legend()
    fig.tight_layout();fig.savefig(out/f'{stem}.png',dpi=160);plt.close(fig)

def plot_markov_matrix(out, matrix):
    out=Path(out);out.mkdir(parents=True,exist_ok=True); labels=['GOOD','MODERATE','POOR']
    fig,ax=plt.subplots(figsize=(5,4));im=ax.imshow(matrix,vmin=0,vmax=1,cmap='Blues')
    ax.set_xticks(range(3),labels);ax.set_yticks(range(3),labels);ax.set_xlabel('Next state');ax.set_ylabel('Current state');ax.set_title('Markov transition probabilities')
    for i in range(3):
        for j in range(3):ax.text(j,i,f'{matrix[i][j]:.2f}',ha='center',va='center')
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/'markov_transition_matrix.png',dpi=160);plt.close(fig)


def plot_dsbsc_modulation(out, fs, message, modulated, carrier_hz, carrier_amplitude=1.0, duration=0.25, stem='dsb_sc_modulation'):
    """Dedicated DSB-SC illustration: baseband message, carrier and product."""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    message=np.asarray(message,float).ravel(); modulated=np.asarray(modulated,float).ravel()
    n=min(len(message),len(modulated),max(8,int(round(duration*fs))))
    t=np.arange(n)/fs
    carrier=float(carrier_amplitude)*np.cos(2*np.pi*float(carrier_hz)*t)
    fig,axs=plt.subplots(3,1,figsize=(11,7),sharex=True)
    axs[0].plot(t,message[:n],lw=1); axs[0].set_ylabel('Amplitude'); axs[0].set_title('Preprocessed EEG message m(t)')
    axs[1].plot(t,carrier,lw=1); axs[1].set_ylabel('Amplitude'); axs[1].set_title(f'Carrier c(t), {carrier_hz:g} Hz')
    axs[2].plot(t,modulated[:n],lw=1); axs[2].set_ylabel('Amplitude'); axs[2].set_xlabel('Time (s)'); axs[2].set_title('DSB-SC output s(t) = m(t) × c(t)')
    for ax in axs: ax.grid(alpha=.25)
    fig.suptitle('DSB-SC modulation: message, carrier and modulated signal')
    fig.tight_layout(); fig.savefig(out/f'{stem}.png',dpi=180); plt.close(fig)


def plot_window_waveforms(out, fs, windows, max_windows=6, stem='window_wise_signal'):
    """Plot consecutive preprocessed EEG windows as individually labelled panels."""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    arr=np.asarray(windows,float)
    if arr.ndim != 2 or arr.shape[0] == 0: return
    count=min(int(max_windows),arr.shape[0]); cols=2; rows=int(np.ceil(count/cols))
    fig,axs=plt.subplots(rows,cols,figsize=(12,2.7*rows),squeeze=False)
    t=np.arange(arr.shape[1])/fs
    for i,ax in enumerate(axs.ravel()):
        if i<count:
            ax.plot(t,arr[i],lw=.8)
            ax.set_title(f'Window {i+1}')
            ax.set_ylabel('EEG amplitude')
            ax.set_xlabel('Time within window (s)')
            ax.grid(alpha=.25)
        else:
            ax.axis('off')
    fig.suptitle('Window-wise preprocessed EEG waveforms')
    fig.tight_layout(); fig.savefig(out/f'{stem}.png',dpi=180); plt.close(fig)


def plot_ls_methodology(out, reference, estimate, gain, stem='least_squares_methodology'):
    """Show scalar LS objective, its derivative and positive curvature."""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    ref=np.asarray(reference,float).ravel(); est=np.asarray(estimate,float).ravel()
    n=min(len(ref),len(est)); ref=ref[:n]; est=est[:n]
    curvature=2.0*float(np.dot(est,est))
    jmin=float(np.sum((ref-float(gain)*est)**2))
    span=max(1.0,abs(float(gain))*1.5)
    gs=np.linspace(float(gain)-span,float(gain)+span,401)
    objective=np.array([np.sum((ref-g*est)**2) for g in gs])
    derivative=2.0*(gs*float(np.dot(est,est))-float(np.dot(ref,est)))
    fig,axs=plt.subplots(2,1,figsize=(9,7),sharex=True)
    axs[0].plot(gs,objective,lw=1.6); axs[0].axvline(gain,color='black',ls='--',label=f'Estimated optimum g*={gain:.5g}')
    axs[0].scatter([gain],[jmin],zorder=3); axs[0].set_ylabel('J(g)'); axs[0].set_title('Convex least-squares objective'); axs[0].legend(); axs[0].grid(alpha=.25)
    axs[1].plot(gs,derivative,lw=1.4); axs[1].axhline(0,color='black',lw=.8); axs[1].axvline(gain,color='black',ls='--')
    axs[1].set_xlabel('Scalar gain g'); axs[1].set_ylabel("J'(g)"); axs[1].set_title(f"Derivative; constant second derivative J''(g) = {curvature:.5g} > 0"); axs[1].grid(alpha=.25)
    fig.suptitle('Offline reference-assisted scalar least-squares estimation')
    fig.tight_layout(); fig.savefig(out/f'{stem}.png',dpi=180); plt.close(fig)
    return {'estimator':'scalar reference-assisted least squares',
            'objective':'J(g) = sum((reference - g * recovered_signal)^2)',
            'estimated_gain':float(gain),'minimum_objective':jmin,
            'second_derivative':curvature,'strictly_convex':bool(curvature>0),
            'samples_used':int(n),
            'limitation':'Uses the known clean reference; offline evaluation/calibration only, not blind receiver estimation.'}
