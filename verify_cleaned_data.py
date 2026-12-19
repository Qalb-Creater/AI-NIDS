import pandas as pd
import numpy as np
from pathlib import Path

folder = Path("dataset/processed")

for file in folder.glob("*.csv"):

    print("\n" + "=" * 50)
    print("FILE:", file.name)

    total_rows = 0
    missing = 0
    infinite = 0
    labels = {}

    for chunk in pd.read_csv(
        file,
        chunksize=100000,
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()

        total_rows += len(chunk)

        missing += chunk.isnull().sum().sum()

        numeric = chunk.select_dtypes(include="number")
        infinite += np.isinf(numeric).sum().sum()

        labels.update(
            chunk["Label"].value_counts().to_dict()
        )

    print("Total rows:", total_rows)
    print("Missing values:", missing)
    print("Infinite values:", infinite)
    print("Labels:", labels)

print("\nVerification completed!")