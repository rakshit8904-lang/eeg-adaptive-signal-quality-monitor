from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
def load_config(path=None):
 p=Path(path) if path else ROOT/'config/default_config.json'
 cfg=json.loads(p.read_text(encoding='utf-8'))
 for key in ('simulation_fs_hz','carrier_hz'):
  if cfg[key] <= 0: raise ValueError(f'{key} must be positive')
 nyq=cfg['simulation_fs_hz']/2
 max_freq=max([cfg['carrier_hz']+max(cfg['preprocess_band_hz'])]+[i['frequency_hz'] for i in cfg['interferers']])
 if max_freq >= nyq: raise ValueError(f'Highest configured frequency {max_freq:g} Hz must be below Nyquist {nyq:g} Hz')
 lo,hi=cfg['preprocess_band_hz']
 if not 0<lo<hi<nyq: raise ValueError('Invalid preprocessing band')
 if not 0<=cfg['pde_r']<=0.5: raise ValueError('PDE r must satisfy 0 <= r <= 0.5')
 return cfg
