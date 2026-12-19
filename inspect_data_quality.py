
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter

folder = Path("dataset/raw/MachineLearningCVE")

for file in folder.glob("*.csv"):

    print("\n" + "=" * 60)
    print("FILE:", file.name)

    total_rows = 0
    labels = Counter()
    missing_values = Counter()
    infinite_values = Counter()

    for chunk in pd.read_csv(
        file,
        chunksize=100000,
        low_memory=False
    ):
        chunk.columns = chunk.columns.str.strip()

        total_rows += len(chunk)

        if "Label" in chunk.columns:
            chunk["Label"] = chunk["Label"].astype(str).str.strip()
            labels.update(chunk["Label"].value_counts().to_dict())

        missing_values.update(chunk.isnull().sum().to_dict())

        numeric_data = chunk.select_dtypes(include="number")
        infinite_values.update(
            np.isinf(numeric_data).sum().to_dict()
        )

    print("Total rows:", total_rows)
    print("Attack labels:", dict(labels))
    print("Missing values:", {
        k: v for k, v in missing_values.items() if v > 0
    })
    print("Infinite values:", {
        k: v for k, v in infinite_values.items() if v > 0
    })

print("\nDataset inspection completed!")
