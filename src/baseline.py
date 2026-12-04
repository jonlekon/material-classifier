# built majority-class baseline
# predicts the majority class for all images in the test set
#gives you the accuracy of this baseline model

## 1. read in the splits.csv wth csv.DictReader

import csv
from collections import Counter
from pathlib import Path

project_dir = Path(__file__).resolve().parents[1]
csv_path = project_dir / "splits.csv"

with csv_path.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

print (rows[0])  # Print the first row to check the structure
print (len(rows))  # Print the total number of rows to check how many entries we have

# find most frequent label in the training set

# start with empty Counter() and loop over rows
train_labels = [row["label"] for row in rows if row["split"] == "train"]
train_counts = Counter(train_labels)

predicted_label, count = train_counts.most_common(1)[0]
print(predicted_label, count)

# check how often that prediction is correct
correct = 0
validation_total = 0

for row in rows:
    if row["split"] == "val":
        validation_total += 1
        if row["label"] == predicted_label:
            correct += 1

print(f"Baseline accuracy: {correct / validation_total:.1%}")