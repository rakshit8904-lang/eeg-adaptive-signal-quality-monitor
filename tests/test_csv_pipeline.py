import pandas as pd
import numpy as np
from pathlib import Path
from src.data_loader import load_csv_channel
from src.preprocessing import preprocess

def test_csv_loader_reads_channel_and_subject():
    p=Path('data/raw/s14_ex07.csv')
    x,fs,meta=load_csv_channel(p,'Cz',200.0,1.0)
    assert len(x)==24000 and fs==200.0 and meta['subject']=='S14'
    assert np.isfinite(x).all()

def test_csv_pipeline_resamples_and_filters():
    x,fs,meta=load_csv_channel(Path('data/raw/s14_ex07.csv'),'Cz',200.0,1.0)
    raw,clean,outfs,pm=preprocess(x,fs,512.0,(1.0,30.0),input_scale_to_uv=1.0,amplitude_units='dataset_units_unverified')
    assert outfs==512.0 and len(clean)==61440 and len(raw)==61440
    assert np.isfinite(clean).all()

def test_all_twenty_uploaded_recordings_present():
    files=sorted(Path('data/raw').glob('*.csv'))
    assert len(files)==20
    required={'T7','F8','Cz','P4'}
    for p in files:
        frame=pd.read_csv(p,nrows=2)
        assert required.issubset(frame.columns)
