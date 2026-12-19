
import pandas as pd
from pathlib import Path

folder = Path("dataset/raw/MachineLearningCVE")

for file in folder.glob("*.csv"):
    print("\n" + "=" * 60)
    print("FILE:", file.name)

    data = pd.read_csv(file, nrows=5, low_memory=False)

    print("Columns:", len(data.columns))
    print("Sample rows:")
    print(data.head(2))
    print("Column names:")
    print(data.columns.tolist())
