
import pandas as pd
import numpy as np
from pathlib import Path

folder = Path("dataset/processed")
all_samples = []

chunk_size = 100000
samples_per_class = 2000

print("Preparing training dataset...")

for file in folder.glob("*.csv"):

    print("\nProcessing:", file.name)

    for chunk in pd.read_csv(
        file,
        chunksize=chunk_size,
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()
        chunk["Label"] = chunk["Label"].astype(str).str.strip()

        # Convert labels into binary classes
        chunk["Label"] = np.where(
            chunk["Label"] == "BENIGN",
            0,
            1
        )

        # Select a sample from each class
        benign = chunk[chunk["Label"] == 0]
        attack = chunk[chunk["Label"] == 1]

        benign_sample = benign.sample(
            n=min(len(benign), samples_per_class),
            random_state=42
        )

        attack_sample = attack.sample(
            n=min(len(attack), samples_per_class),
            random_state=42
        )

        all_samples.append(benign_sample)
        all_samples.append(attack_sample)

# Combine samples
data = pd.concat(all_samples, ignore_index=True)

# Remove duplicate rows
data = data.drop_duplicates()

# Separate features and target
X = data.drop(columns=["Label"])
y = data["Label"]

# Ensure all features are numeric
X = X.apply(pd.to_numeric, errors="coerce")

# Replace invalid values and remove affected rows
X = X.replace([np.inf, -np.inf], np.nan)

valid_rows = X.notna().all(axis=1)

X = X.loc[valid_rows]
y = y.loc[valid_rows]

# Recombine and save
data = X.copy()
data["Label"] = y

output = folder / "training_data.csv"
data.to_csv(output, index=False)

print("\nTraining dataset prepared!")
print("Total samples:", len(data))
print("Normal traffic (0):", (data["Label"] == 0).sum())
print("Attack traffic (1):", (data["Label"] == 1).sum())
print("Number of features:", len(X.columns))
print("Saved to:", output)
