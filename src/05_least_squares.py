import numpy as np
import pandas as pd
from common import RESULTS, GRAPHS, rmse, snr_db, save_json, plot_signal

def fit_sinusoidal_basis(y, fs, freq_hz):
    n = len(y)
    t = np.arange(n)/fs
    w = 2*np.pi*freq_hz
    X = np.column_stack([np.cos(w*t), np.sin(w*t), np.ones(n)])
    # Tiny ridge term stabilizes the fit without materially changing the result.
    lam = 1e-8
    theta = np.linalg.solve(X.T@X + lam*np.eye(X.shape[1]), X.T@y)
    estimate = X@theta
    residual = y-estimate
    amp = float(np.hypot(theta[0], theta[1]))
    return {"coefficients": theta, "estimate": estimate, "residual": residual,
            "amplitude": amp, "noise_power": float(np.mean(residual**2)),
            "signal_power": float(np.mean((estimate-np.mean(estimate))**2)),
            "snr_db": float(10*np.log10(max(np.mean((estimate-np.mean(estimate))**2),1e-15) /
                                         max(np.mean(residual**2),1e-15)))}

def main():
    d = np.load(RESULTS / "04_synchronized.npz", allow_pickle=True)
    clean, y, fs = d["clean"], d["corrected"], float(d["fs"])
    rows = []
    fitted = np.empty_like(y)
    for i in range(y.shape[0]):
        for j in range(y.shape[1]):
            # EEG is broadband, so use a multi-frequency Fourier basis rather than one sinusoid.
            n = y.shape[-1]
            t = np.arange(n)/fs
            freqs = np.arange(1.0, min(31.0, fs/2), 1.0)
            cols = [np.ones(n)]
            for f in freqs:
                cols.extend([np.cos(2*np.pi*f*t), np.sin(2*np.pi*f*t)])
            X = np.column_stack(cols)
            lam = 1e-6
            theta = np.linalg.solve(X.T@X + lam*np.eye(X.shape[1]), X.T@y[i,j])
            fit = X@theta
            fitted[i,j] = fit
            resid = y[i,j]-fit
            rows.append({"recording_index": i, "window_index": j,
                         "reference_rmse": rmse(clean[i,j], y[i,j]),
                         "reconstruction_snr_db": snr_db(clean[i,j], y[i,j]),
                         "ls_residual_power": float(np.mean(resid**2)),
                         "ls_fit_rmse": float(np.sqrt(np.mean(resid**2))),
                         "estimated_signal_power": float(np.mean((fit-fit.mean())**2))})
    pd.DataFrame(rows).to_csv(RESULTS / "05_least_squares_metrics.csv", index=False)
    np.savez_compressed(RESULTS / "05_least_squares.npz", clean=clean, received=y,
                        fitted=fitted, fs=np.array(fs))
    plot_signal(GRAPHS / "05_least_squares_fit.png",
                {"synchronized output": y[0,0], "LS Fourier fit": fitted[0,0]},
                "Least-squares Fourier-basis fit", fs)
    save_json(RESULTS / "05_ls_summary.json",
              {"method": "ridge-stabilized least squares using a 1-Hz Fourier basis",
               "regularization": 1e-6, "windows_evaluated": len(rows)})
    print(f"Least-squares fit complete for {len(rows)} windows.")
if __name__ == "__main__":
    main()
