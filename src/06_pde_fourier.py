
import numpy as np
import pandas as pd

from common import (
    RESULTS,
    GRAPHS,
    rmse,
    snr_db,
    save_json,
    plot_signal,
    plot_spectrum,
)


def pde_diffusion(x, iterations=2, r=0.05):
    if not (0 <= r <= 0.5):
        raise ValueError("r must be between 0 and 0.5.")

    u = np.asarray(x, dtype=float).copy()

    for _ in range(iterations):
        old = u.copy()

        left = np.r_[old[0], old[:-1]]
        right = np.r_[old[1:], old[-1]]

        u = old + r * (left - 2 * old + right)

    return u


def main():
    data = np.load(
        RESULTS / "05_least_squares.npz",
        allow_pickle=True,
    )

    clean = data["clean"].astype(float)
    received = data["received"].astype(float)
    fs = float(data["fs"])

    # Compare multiple smoothing strengths.
    settings = [
        (0, 0.00),
        (1, 0.01),
        (2, 0.01),
        (2, 0.025),
        (2, 0.05),
        (5, 0.025),
        (5, 0.05),
        (10, 0.025),
    ]

    rows = []
    candidates = {}

    for iterations, r in settings:
        recovered = np.empty_like(received)

        for i in range(received.shape[0]):
            for j in range(received.shape[1]):
                recovered[i, j] = pde_diffusion(
                    received[i, j],
                    iterations=iterations,
                    r=r,
                )

                rows.append({
                    "recording_index": i,
                    "window_index": j,
                    "iterations": iterations,
                    "r": r,
                    "rmse": rmse(
                        clean[i, j], recovered[i, j]
                    ),
                    "snr_db": snr_db(
                        clean[i, j], recovered[i, j]
                    ),
                })

        candidates[(iterations, r)] = recovered

    metrics = pd.DataFrame(rows)

    metrics.to_csv(
        RESULTS / "06_pde_metrics.csv",
        index=False,
    )

    summary = (
        metrics.groupby(["iterations", "r"])
        .agg(
            mean_rmse=("rmse", "mean"),
            mean_snr_db=("snr_db", "mean"),
        )
        .reset_index()
    )

    summary["rmse_change_vs_original"] = (
        summary["mean_rmse"]
        - summary.loc[
            (summary["iterations"] == 0)
            & (summary["r"] == 0.0),
            "mean_rmse",
        ].iloc[0]
    )

    summary["snr_change_db_vs_original"] = (
        summary["mean_snr_db"]
        - summary.loc[
            (summary["iterations"] == 0)
            & (summary["r"] == 0.0),
            "mean_snr_db",
        ].iloc[0]
    )

    summary.to_csv(
        RESULTS / "06_pde_parameter_comparison.csv",
        index=False,
    )

    # Select the lowest mean RMSE among the tested settings.
    # This is an exploratory in-sample comparison, not an unbiased
    # test-set estimate.
    best = summary.loc[summary["mean_rmse"].idxmin()]

    best_iterations = int(best["iterations"])
    best_r = float(best["r"])

    best_signal = candidates[(best_iterations, best_r)]

    np.savez_compressed(
        RESULTS / "06_pde.npz",
        clean=clean,
        received=received,
        pde=best_signal,
        fs=np.array(fs),
    )

    plot_signal(
        GRAPHS / "06_pde_before_after.png",
        {
            "original received": received[0, 0],
            "PDE output": best_signal[0, 0],
            "clean reference": clean[0, 0],
        },
        "PDE diffusion comparison",
        fs,
    )

    plot_spectrum(
        GRAPHS / "06_pde_spectrum.png",
        {
            "original received": received[0, 0],
            "PDE output": best_signal[0, 0],
        },
        "PDE smoothing — spectral effect",
        fs,
    )

    save_json(
        RESULTS / "06_pde_summary.json",
        {
            "selected_iterations": best_iterations,
            "selected_r": best_r,
            "mean_rmse": float(best["mean_rmse"]),
            "mean_snr_db": float(best["mean_snr_db"]),
            "selection_method": (
                "Lowest mean reconstruction RMSE among tested settings."
            ),
            "warning": (
                "Settings were compared on the available recordings. "
                "Because the clean reference was used for selection, "
                "these results are exploratory and may be optimistic."
            ),
        },
    )

    print("\nPDE parameter comparison:")
    print(summary.round(3).to_string(index=False))

    print(
        f"\nSelected settings: iterations={best_iterations}, "
        f"r={best_r}"
    )

    print("\nSaved 06_pde_parameter_comparison.csv")


if __name__ == "__main__":
    main()
