
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parents[3]

file_path = (
    project_root
    / "ml"
    / "data"
    / "raw"
    / "amaravati_weather_2015_2025.csv"
)

df = pd.read_csv(file_path)

print("\n--- DATASET INFORMATION ---")
print(df.info())

print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- RAINFALL STATISTICS ---")
print(df["precipitation_sum"].describe())

print("\n--- TEMPERATURE STATISTICS ---")
print(df["temperature_2m_mean"].describe())
