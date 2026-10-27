
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import RESULTS, GRAPHS


def main():
    path = RESULTS / "13_receiver_robustness.csv"

    if not path.exists():
        raise FileNotFoundError(
            "Run src/13_receiver_robustness.py first."
        )

    data = pd.read_csv(path)
    GRAPHS.mkdir(parents=True, exist_ok=True)

    # 1. SNR versus frequency error for each phase error.
    plt.figure()

    for phase in sorted(data["phase_error_deg"].unique()):
        subset = data[
            data["phase_error_deg"] == phase
        ].sort_values("frequency_error_hz")

        plt.plot(
            subset["frequency_error_hz"],
            subset["mean_snr_db"],
            marker="o",
            label=f"{phase} degree phase error",
        )

    plt.xlabel("Frequency error (Hz)")
    plt.ylabel("Mean SNR (dB)")
    plt.title("Receiver Robustness: SNR vs Frequency Error")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        GRAPHS / "14_snr_vs_frequency_error.png",
        dpi=200,
    )
    plt.close()

    # 2. SNR versus phase error for each frequency error.
    plt.figure()

    for frequency in sorted(
        data["frequency_error_hz"].unique()
    ):
        subset = data[
            data["frequency_error_hz"] == frequency
        ].sort_values("phase_error_deg")

        plt.plot(
            subset["phase_error_deg"],
            subset["mean_snr_db"],
            marker="o",
            label=f"{frequency} Hz frequency error",
        )

    plt.xlabel("Phase error (degrees)")
    plt.ylabel("Mean SNR (dB)")
    plt.title("Receiver Robustness: SNR vs Phase Error")
    plt.grid(True)
    plt.legend(ncol=2)
    plt.tight_layout()

    plt.savefig(
        GRAPHS / "14_snr_vs_phase_error.png",
        dpi=200,
    )
    plt.close()

    # 3. Heatmap of SNR across the tested conditions.
    table = data.pivot(
        index="phase_error_deg",
        columns="frequency_error_hz",
        values="mean_snr_db",
    )

    plt.figure()

    image = plt.imshow(
        table.values,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
    )

    plt.xticks(
        range(len(table.columns)),
        [str(x) for x in table.columns],
    )
    plt.yticks(
        range(len(table.index)),
        [str(x) for x in table.index],
    )

    plt.xlabel("Frequency error (Hz)")
    plt.ylabel("Phase error (degrees)")
    plt.title("Receiver Robustness SNR Heatmap")

    plt.colorbar(image, label="Mean SNR (dB)")
    plt.tight_layout()

    plt.savefig(
        GRAPHS / "14_snr_robustness_heatmap.png",
        dpi=200,
    )
    plt.close()

    print("Robustness graphs generated:")
    print(GRAPHS / "14_snr_vs_frequency_error.png")
    print(GRAPHS / "14_snr_vs_phase_error.png")
    print(GRAPHS / "14_snr_robustness_heatmap.png")


if __name__ == "__main__":
    main()
