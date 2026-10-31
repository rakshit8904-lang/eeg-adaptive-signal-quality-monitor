from pathlib import Path
import argparse,json,warnings
import numpy as np,pandas as pd
from .config import ROOT,load_config
from .data_loader import load_edf,load_csv_channel
from .preprocessing import preprocess
from .modulation import dsb_sc
from .channel import apply_channel,sir_db
from .synchronization import make_pilot_preamble,estimate_offset_from_pilot_beat
from .demodulation import coherent_demodulate
from .pde_smoothing import diffuse
from .feature_extraction import extract_features,FEATURES
from .labeling import label_sir
from .evaluation import metrics,least_squares_gain
from .model_training import train_models
from .markov_tracking import transition_matrix_by_recording,smooth_states
from .visualization import (plot_signals,plot_spectrum,plot_feature_difference,plot_confusion,
 plot_window_trends,plot_model_comparison,plot_sync_errors,plot_ls_objective,
 plot_pde_fourier,plot_markov_matrix,plot_dsbsc_modulation,
 plot_window_waveforms,plot_ls_methodology)

def process_recording(path,cfg,experiment,outroot,seed,channel_name=None):
 if path.suffix.lower()=='.csv':
  channel_name=channel_name or cfg.get('csv_channels',['Cz'])[0]
  raw,source_fs,meta=load_csv_channel(path,channel_name,cfg.get('source_sampling_rate_hz'),cfg.get('csv_scale_to_microvolts',1.0))
  scale=1.0; units=cfg.get('csv_amplitude_units','dataset_units_unverified')
 else:
  raw,source_fs,meta=load_edf(path,cfg.get('channel_name'))
  scale=1e6; units='microvolts'
 recording_id=f"{path.stem}_{channel_name}" if channel_name else path.stem
 subject_id=meta.get('subject',path.stem)
 raw_res,clean,fs,pm=preprocess(raw,source_fs,cfg['simulation_fs_hz'],tuple(cfg['preprocess_band_hz']),input_scale_to_uv=scale,amplitude_units=units)
 win=int(round(cfg['window_seconds']*fs)); usable=(len(clean)//win)*win
 if usable<win*2: raise ValueError(f'{recording_id}: need at least two windows of {cfg["window_seconds"]} s')
 raw=raw[:int(len(raw)*min(1,usable/len(clean)))]
 clean=clean[:usable]; wins=clean.reshape(-1,win)
 out=Path(outroot)/('experiment1' if experiment==1 else 'experiment2'); out.mkdir(parents=True,exist_ok=True)
 rows=[]; evalrows=[]; first=None; rng=np.random.default_rng(seed)
 # Balanced but shuffled SIR assignments avoid an artificial GOOD→MODERATE→POOR cycle.
 target_sirs = np.tile(np.array([15.0, 5.0, -5.0]), int(np.ceil(len(wins)/3)))[:len(wins)] if experiment==1 else np.array([])
 if experiment==1: rng.shuffle(target_sirs)
 plot_signals(out,f'00_raw_vs_preprocessed_{recording_id}',fs,{'resampled/detrended EEG':raw_res[:min(len(raw_res),win)],'bandpass EEG':clean[:min(len(clean),win)]},f'{recording_id}: raw vs preprocessed EEG')
 for wi,msg in enumerate(wins):
  # Pilot-only preamble is separate from EEG payload; it makes offset estimation identifiable.
  tp,pilot=make_pilot_preamble(fs,cfg['carrier_hz'],cfg['pilot_duration_seconds'],cfg['pilot_amplitude'])
  t,tx=dsb_sc(msg,fs,cfg['carrier_hz'],cfg['carrier_amplitude'])
  tones=[dict(item) for item in cfg['interferers']] if experiment==1 else []
  # Representative SIR operating points lie inside research-informed bands
  # adapted from Grosselin et al. (2019): GOOD >=10 dB, MODERATE 0 to <10 dB,
  # POOR <0 dB. The paper reports SNR bands; here they are applied to SIR
  # because the controlled additive contaminant is sinusoidal interference.
  # Labels are recomputed from measured signal/interference powers below.
  target_sir = float(target_sirs[wi]) if experiment==1 else None
  if tones:
   base_components=[]
   for item in tones:
    base_components.append(float(item['amplitude'])*np.cos(2*np.pi*float(item['frequency_hz'])*np.arange(len(tx))/fs+float(item.get('phase_rad',0.0))))
   base_interf=np.sum(base_components,axis=0)
   base_power=float(np.mean(base_interf**2)); target_power=float(np.mean(tx**2))/(10**(target_sir/10))
   amp_scale=np.sqrt(target_power/max(base_power,1e-30))
   for item in tones:item['amplitude']=float(item['amplitude'])*float(amp_scale)
  rxpayload,interf,noise,params=apply_channel(tx,fs,tones,seed+wi)
  npre=len(pilot); rxpilot=pilot
  # Receiver mismatch acts on its local oscillator. Mix the actual received pilot RF
  # samples with that imperfect LO; the resulting beat is the estimator's only input.
  ftrue=cfg['receiver_frequency_offset_hz']; phtrue=np.deg2rad(cfg['receiver_phase_offset_deg'])
  tpre=np.arange(npre)/fs
  # Complex I/Q mixing yields a signed frequency/phase beat, unlike a real cosine
  # mixer whose frequency sign is ambiguous. The true offset exists only in the
  # simulated receiver oscillator used to produce these measurements.
  lo_complex=np.exp(1j*(2*np.pi*(cfg['carrier_hz']+ftrue)*tpre+phtrue))
  pilot_mixed=2.0*rxpilot*np.conjugate(lo_complex)
  from scipy.signal import butter,sosfiltfilt
  pilot_lpf=butter(4,min(12.0,fs/2-1),btype='lowpass',fs=fs,output='sos')
  pilot_beat=sosfiltfilt(pilot_lpf,pilot_mixed)
  fhat,phat,syncdiag=estimate_offset_from_pilot_beat(pilot_beat,fs)
  # Received payload contains channel tones; the receiver uses impaired LO then the estimated correction.
  payload_elapsed=npre/fs
  impaired_payload_phase=phtrue+2*np.pi*ftrue*payload_elapsed
  estimated_payload_phase=phat+2*np.pi*fhat*payload_elapsed
  # The correction is applied to the impaired receiver LO: residual LO errors are
  # (true offset - estimated offset), not the estimated offset itself.
  corrected_frequency_residual=ftrue-fhat
  corrected_payload_phase=impaired_payload_phase-estimated_payload_phase
  impaired=coherent_demodulate(rxpayload,fs,cfg['carrier_hz'],max(cfg['preprocess_band_hz'][1]+2,35),ftrue,impaired_payload_phase)
  corrected=coherent_demodulate(rxpayload,fs,cfg['carrier_hz'],max(cfg['preprocess_band_hz'][1]+2,35),corrected_frequency_residual,corrected_payload_phase)
  ideal=coherent_demodulate(rxpayload,fs,cfg['carrier_hz'],max(cfg['preprocess_band_hz'][1]+2,35),0.0,0.0)
  smoothed=diffuse(corrected,cfg['pde_r'],cfg['pde_steps'])
  # Feature extraction follows the requested PDE stage. The classifier sees only
  # receiver-derived smoothed samples; the clean reference is reserved for evaluation.
  frow=extract_features(smoothed,fs); frow.update({'recording':recording_id,'subject':subject_id,'channel':channel_name or meta.get('channel','unknown'),'window':wi,'experiment':f'Experiment {experiment}','feature_signal':'pde_smoothed_receiver'})
  if experiment==1:
   p_sig=float(np.mean(tx**2)); p_int=float(np.mean(interf**2)) if len(interf)>0 else 0.0
   sir=sir_db(tx,interf) if p_int>0 else 120.0
   frow['label']=label_sir(sir,cfg['sir_good_db'],cfg['sir_moderate_db'])
   evalm=metrics(msg,corrected); evalm.update({'recording':recording_id,'subject':subject_id,'channel':channel_name or meta.get('channel','unknown'),'window':wi,'experiment':'Experiment 1','target_sir_db':target_sir,'sir_db':sir,'sync_true_frequency_offset_hz':ftrue,'sync_estimated_frequency_offset_hz':fhat,'sync_frequency_error_hz':fhat-ftrue,'sync_corrected_frequency_residual_hz':corrected_frequency_residual,'sync_true_phase_offset_deg':np.rad2deg(phtrue),'sync_estimated_phase_offset_deg':np.rad2deg(phat),'sync_phase_error_deg':np.rad2deg(np.angle(np.exp(1j*(phat-phtrue)))),'sync_corrected_phase_residual_deg':float(np.rad2deg(corrected_payload_phase)),
    'payload_receiver_phase_correction_deg':float(np.rad2deg(corrected_payload_phase))})
   g=least_squares_gain(msg,corrected); evalm['offline_reference_assisted_gain']=g; evalm['offline_gain_corrected_rmse']=metrics(msg,g*corrected)['rmse'];evalrows.append(evalm)
   if wi==0:
    phase_deg=abs(float(cfg['receiver_phase_offset_deg'])); phase_plus=coherent_demodulate(rxpayload,fs,cfg['carrier_hz'],max(cfg['preprocess_band_hz'][1]+2,35),ftrue, np.deg2rad(phase_deg)+2*np.pi*ftrue*payload_elapsed)
    phase_minus=coherent_demodulate(rxpayload,fs,cfg['carrier_hz'],max(cfg['preprocess_band_hz'][1]+2,35),ftrue,-np.deg2rad(phase_deg)+2*np.pi*ftrue*payload_elapsed)
    plot_signals(out,f'04_leading_lagging_phase_{recording_id}',fs,{'reference EEG':msg,'leading LO phase (+25°)':phase_plus,'lagging LO phase (-25°)':phase_minus,'pilot-estimated correction':corrected},'Leading vs lagging receiver phase comparison')
    plot_ls_objective(out,msg,corrected,g,stem=f'least_squares_gain_objective_{recording_id}')
    ls_details=plot_ls_methodology(out,msg,corrected,g,stem=f'least_squares_methodology_{recording_id}')
    (out/f'least_squares_methodology_{recording_id}.json').write_text(json.dumps(ls_details,indent=2))
    plot_pde_fourier(out,corrected,smoothed,fs,cfg['pde_r'],cfg['pde_steps'],stem=f'pde_fourier_analysis_{recording_id}')
  else:
   frow['label']='UNLABELLED'; evalrows.append({'recording':recording_id,'subject':subject_id,'channel':channel_name or meta.get('channel','unknown'),'window':wi,'experiment':'Experiment 2','reference_metrics_available':False,'note':'No independent clean physiological reference; no accuracy computed.'})
  rows.append(frow)
  if first is None:first=(msg,tx,rxpayload,ideal,impaired,corrected,smoothed,fs,raw_res,clean)
  # Save signal arrays per recording/window as compressed numeric data for reproducibility.
  if cfg.get('save_window_arrays',False): np.savez_compressed(out/f'{recording_id}_window_{wi:04d}.npz',message=msg,transmitted=tx,received=rxpayload,ideal_demodulated=ideal,impaired_demodulated=impaired,sync_corrected=corrected,pde_smoothed=smoothed,interference=interf[npre:],noise=noise[npre:],fs=fs)
 if first:
  msg,tx,rx,ideal,impaired,corrected,smoothed,fs,rawtrace,cleantrace=first
  plot_dsbsc_modulation(out,fs,msg,tx,cfg['carrier_hz'],cfg['carrier_amplitude'],stem=f'dsb_sc_modulation_{recording_id}')
  plot_window_waveforms(out,fs,wins,max_windows=6,stem=f'window_wise_signal_{recording_id}')
  plot_signals(out,'01_message_transmit_receive',fs,{'EEG message':msg,'DSB-SC transmitted':tx,'received (channel)':rx},f'{recording_id}: message, transmitted and received')
  plot_spectrum(out,'02_transmission_spectrum',fs,{'transmitted':tx,'received':rx},f'{recording_id}: transmission spectrum')
  plot_signals(out,'03_receiver_stages',fs,{'reference EEG':msg,'ideal receiver':ideal,'impaired receiver':impaired,'estimated-correction receiver':corrected,'PDE smoothed':smoothed},f'{recording_id}: receiver-stage comparison')
 pd.DataFrame(rows).to_csv(out/f'receiver_features_{recording_id}.csv',index=False)
 pd.DataFrame(evalrows).to_csv(out/f'evaluation_metrics_{recording_id}.csv',index=False)
 (out/f'run_metadata_{recording_id}.json').write_text(json.dumps({'input':meta,'recording_id':recording_id,'subject':subject_id,'channel':channel_name or meta.get('channel','unknown'),'preprocessing':pm,'experiment':experiment,'window_count':len(wins),'simulation_fs_hz':fs,'carrier_hz':cfg['carrier_hz'],'interference_added':bool(experiment==1),'interferer_count':len(cfg['interferers']) if experiment==1 else 0,'leading_lagging_phase_scenarios_generated':bool(experiment==1),'receiver_frequency_offset_hz':cfg['receiver_frequency_offset_hz'],'receiver_phase_offset_deg':cfg['receiver_phase_offset_deg'],'awgn_enabled':False,'feature_extraction_input':'PDE-smoothed receiver output','sir_class_boundaries_db':{'GOOD_min':cfg['sir_good_db'],'MODERATE_min':cfg['sir_moderate_db'],'POOR_max_exclusive':cfg['sir_moderate_db']},'representative_sir_targets_db':sorted(set(target_sirs.tolist())) if experiment==1 else [],'note':'Experiment 1 adds exactly three configured sinusoidal interferers after DSB-SC modulation and generates leading/lagging receiver phase comparisons. Experiment 2 adds no synthetic channel interference and does not generate leading/lagging comparison cases. No AWGN is used.'},indent=2))
 return pd.DataFrame(rows),pd.DataFrame(evalrows)

def run(experiment='both',data=None,config=None,output=None,seed=None):
 cfg=load_config(config); seed=cfg['seed'] if seed is None else seed; out=Path(output) if output else ROOT/cfg['output_dir'];out.mkdir(parents=True,exist_ok=True)
 data_dir=Path(data) if data else ROOT/cfg['data_dir']
 if data_dir.is_dir(): paths=sorted(list(data_dir.glob('*.csv'))+list(data_dir.glob('*.edf')))
 else: paths=[data_dir]
 if not paths: raise FileNotFoundError(f'No CSV/EDF recordings found at {data_dir}.')
 allrows=[]; allmetrics=[]; exps=[1,2] if experiment=='both' else [int(experiment)]
 tasks=[]
 for p in paths:
  channels=cfg.get('csv_channels',['Cz']) if p.suffix.lower()=='.csv' else [cfg.get('channel_name')]
  for ch in channels: tasks.append((p,ch))
 print(f'Input recordings: {len(paths)} files; channel pipelines: {len(tasks)}; source CSV sampling rate: {cfg.get("source_sampling_rate_hz")} Hz')
 for ex in exps:
  for i,(p,ch) in enumerate(tasks):
   df,met=process_recording(p,cfg,ex,out,seed+i*10000,ch);allrows.append(df);allmetrics.append(met)
 # Train only on Experiment 1's controlled, simulation-derived labels.
 if 1 in exps:
  train_df=pd.concat([d for d in allrows if d['experiment'].iloc[0]=='Experiment 1'],ignore_index=True)
  feature_cols=FEATURES
  fitted,results,train_idx,test_idx=train_models(train_df,feature_cols,seed)
  import joblib
  mdir=out/'models';mdir.mkdir(parents=True,exist_ok=True)
  for name,model in fitted.items():joblib.dump({'model':model,'feature_columns':feature_cols},mdir/f'{name}.joblib')
  summary=[]
  for r in results:
   item={k:v for k,v in r.items() if k not in ('classification_report','test_indices','predictions')};summary.append(item)
   if 'confusion_matrix' in r:plot_confusion(out/'figures',r['model'],r['confusion_matrix'],['GOOD','MODERATE','POOR'])
  (out/'metrics').mkdir(parents=True,exist_ok=True)
  (out/'metrics'/'classifier_metrics.json').write_text(json.dumps(results,indent=2))
  pd.DataFrame(summary).to_csv(out/'metrics'/'classifier_summary.csv',index=False)
  plot_model_comparison(out/'figures',results)
  # Refit deployable models on all labelled Experiment 1 rows after held-out subject evaluation.
  for name,model in fitted.items(): model.fit(train_df[feature_cols].replace([np.inf,-np.inf],np.nan),train_df['label']);joblib.dump({'model':model,'feature_columns':feature_cols},mdir/f'{name}_final.joblib')
  ex2=[d for d in allrows if d['experiment'].iloc[0]=='Experiment 2']
  if ex2:
   e2=pd.concat(ex2,ignore_index=True); pred_rows=[]
   for name,model in fitted.items():
    pred=model.predict(e2[feature_cols]);tmp=e2[['recording','subject','channel','window']].copy();tmp['model']=name;tmp['predicted_quality_state']=pred;tmp['ground_truth_available']=False;pred_rows.append(tmp)
   (out/'experiment2').mkdir(parents=True,exist_ok=True)
   pd.concat(pred_rows).to_csv(out/'experiment2'/'model_predictions_no_ground_truth.csv',index=False)
  # Learn transitions from the training subjects only, and never cross recording/channel boundaries.
  markov_training_df=train_df.iloc[train_idx].copy()
  mat,counts=transition_matrix_by_recording(markov_training_df,cfg['markov_smoothing'])
  pd.DataFrame(mat,index=['GOOD','MODERATE','POOR'],columns=['GOOD','MODERATE','POOR']).to_csv(out/'metrics'/'markov_transition_matrix.csv')
  plot_markov_matrix(out/'figures',mat)
  if ex2:
   seq_frames=[]
   for model_name,model in fitted.items():
    ordered=e2.sort_values(['recording','window']).reset_index(drop=True)
    raw_states=model.predict(ordered[feature_cols].replace([np.inf,-np.inf],np.nan)).tolist(); ordered['_raw_state']=raw_states; tracked=[]
    for _, recording_group in ordered.groupby('recording',sort=True): tracked.extend(smooth_states(recording_group['_raw_state'].tolist(),mat))
    part=ordered[['recording','subject','channel','window']].copy();part['model']=model_name;part['predicted_state']=raw_states;part['markov_smoothed_state']=tracked;seq_frames.append(part)
   pd.concat(seq_frames,ignore_index=True).to_csv(out/'experiment2'/'markov_state_sequence.csv',index=False)
 allf=pd.concat(allrows,ignore_index=True);(out/'metrics').mkdir(parents=True,exist_ok=True);allf.to_csv(out/'metrics'/'feature_table_all_experiments.csv',index=False)
 try:plot_feature_difference(out/'figures',allf,FEATURES)
 except Exception as e:warnings.warn(f'Feature difference plot skipped: {e}')
 pd.concat(allmetrics,ignore_index=True).to_csv(out/'metrics'/'recovery_metrics_all.csv',index=False)
 plot_window_trends(out/'figures',allf)
 mdf=pd.concat(allmetrics,ignore_index=True)
 if 'sync_frequency_error_hz' in mdf: plot_sync_errors(out/'figures',mdf[mdf['experiment']=='Experiment 1'].reset_index(drop=True))
 print(f'Completed requested experiment(s): {experiment}. Outputs: {out.resolve()}')
 print('Experiment 2 predictions do not have ground-truth accuracy unless independent labels are supplied.')

def main():
 ap=argparse.ArgumentParser(description='EEG DSB-SC signal quality monitoring experiments')
 ap.add_argument('--experiment',choices=['1','2','both'],default='both');ap.add_argument('--data',help='EDF file or directory (default: data/raw)');ap.add_argument('--config',help='JSON config path');ap.add_argument('--output',help='Output directory');ap.add_argument('--seed',type=int);ap.add_argument('--test',action='store_true',help='Run unit tests and exit')
 a=ap.parse_args()
 if a.test:
  import subprocess,sys;raise SystemExit(subprocess.call([sys.executable,'-m','pytest','-q']))
 run(a.experiment,a.data,a.config,a.output,a.seed)
if __name__=='__main__':main()
