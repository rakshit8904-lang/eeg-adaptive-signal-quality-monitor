
import pandas as pd
from common import RESULTS

df = pd.read_csv(RESULTS / "07_features.csv")

print("\nSNR statistics by quality class:")
print(
    df.groupby("quality_label")["reconstruction_snr_db"]
    .describe()
    .round(2)
)

print("\nSNR range by quality class:")
print(
    df.groupby("quality_label")["reconstruction_snr_db"]
    .agg(["min", "max", "mean", "std"])
    .round(2)
)

print("\nQuality label counts:")
print(df["quality_label"].value_counts())

print("\nOriginal windows per quality class:")
print(
    df.groupby("quality_label")[
        ["recording_index", "window_index"]
    ]
    .apply(lambda x: x.drop_duplicates().shape[0])
)
