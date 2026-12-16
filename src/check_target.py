
import pandas as pd

df = pd.read_csv("dataset/phishing_websites.csv")

print("All columns:")
for i, column in enumerate(df.columns):
    print(i, repr(column))

print("\nLast column name:")
print(repr(df.columns[-1]))

print("\nLast column values:")
print(df.iloc[:, -1].value_counts())
