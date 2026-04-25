import pandas as pd
from pathlib import Path

csv_path = Path(__file__).parent / "student_file.csv"
df = pd.read_csv(csv_path)
df = df.drop_duplicates(subset=["student_id"])

print(df.head())
print("\nShape:", df.shape)
print("\nMissing values per column:")
print(df.isnull().sum())

