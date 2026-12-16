import pandas as pd
data={
    "url_length": [20, 75, 32, 90, 25, 110, 40, 85],
    "https": [1, 0, 1, 0, 1, 0, 1, 0],
    "num_dots": [1, 4, 2, 5, 1, 6, 2, 4],
    "has_at_symbol": [0, 1, 0, 1, 0, 1, 0, 1],
    "label": [0, 1, 0, 1, 0, 1, 0, 1]
}

df=pd.DataFrame(data)

print("\ncomplete dataset")
print(df)
print("\n\n")
print(df.head())
print("\n\n")
print("\n\n")
print(df["label"].value_counts())
print("\n\n")
print("\n\n")
print(df.shape())

