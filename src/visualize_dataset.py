
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dataset/phishing_websites.csv")

target_column = df.columns[-1]

# Count each target class
class_counts = df[target_column].value_counts()

# Create bar chart
plt.figure(figsize=(8, 5))

class_counts.plot(kind="bar")

plt.title("Phishing Dataset Class Distribution")
plt.xlabel("Target Label")
plt.ylabel("Number of Websites")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("reports/class_distribution.png")

plt.show()
