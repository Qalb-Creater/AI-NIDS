
import pandas as pd
import numpy as np
from pathlib import Path

input_folder = Path("dataset/raw/MachineLearningCVE")
output_folder = Path("dataset/processed")

output_folder.mkdir(parents=True, exist_ok=True)

for file in input_folder.glob("*.csv"):

    print("\nProcessing:", file.name)

    output_file = output_folder / file.name

    total_rows = 0
    saved_rows = 0

    first_chunk = True

    for chunk in pd.read_csv(
        file,
        chunksize=100000,
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()

        chunk["Label"] = chunk["Label"].astype(str).str.strip()

        feature_columns = [
            column for column in chunk.columns
            if column != "Label"
        ]

        for column in feature_columns:
            chunk[column] = pd.to_numeric(
                chunk[column], errors="coerce"
            )

        total_rows += len(chunk)

        chunk = chunk.replace([np.inf, -np.inf], np.nan)

        chunk = chunk.dropna()

        saved_rows += len(chunk)

        chunk.to_csv(
            output_file,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False

    print("Original rows:", total_rows)
    print("Cleaned rows:", saved_rows)
    print("Removed rows:", total_rows - saved_rows)

print("\nDataset cleaning completed!")
