import pandas as pd

print("Loading Fake News dataset...")

fake_data = pd.read_csv("dataset/Fake.csv")

print("Loading True News dataset...")

true_data = pd.read_csv("dataset/True.csv")

print("\n" + "=" * 50)
print("DATASET LOADED SUCCESSFULLY")
print("=" * 50)

print("\nFake News Articles:", len(fake_data))
print("True News Articles:", len(true_data))

print("\nFake News Columns:")
print(fake_data.columns.tolist())

print("\nTrue News Columns:")
print(true_data.columns.tolist())

print("\nFirst Fake News Article:")
print(fake_data.head(1))

print("\nFirst True News Article:")
print(true_data.head(1))