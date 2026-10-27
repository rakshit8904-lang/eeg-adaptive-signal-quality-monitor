import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
STAGES = [
    "01_load_preprocess.py",
    "02_dsb_sc_channel.py",
    "03_coherent_receiver.py",
    "04_sync_estimation.py",
    "05_least_squares.py",
    "06_pde_fourier.py",
    "07_feature_extraction.py",
    "08_ml_classification.py",
    "09_markov_adaptive.py",
]

def main():
    for stage in STAGES:
        print("\n" + "="*72)
        print(f"RUNNING {stage}")
        print("="*72, flush=True)
        result = subprocess.run([sys.executable, str(SRC / stage)], cwd=ROOT)
        if result.returncode != 0:
            raise SystemExit(f"Pipeline stopped: {stage} returned exit code {result.returncode}")
    print("\nPIPELINE COMPLETE")
    print(f"Graphs:  {ROOT / 'outputs' / 'graphs'}")
    print(f"Results: {ROOT / 'outputs' / 'results'}")

if __name__ == "__main__":
    main()
