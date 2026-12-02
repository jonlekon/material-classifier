# creates a csv file with the split of the dataset into train, validation and test sets
# want the three columns: image_path, label, split

from pathlib import Path
import random
import csv

rng = random.Random(42)  # Set a fixed seed for reproducibility


project_dir = Path(__file__).resolve().parents[1]
data_dir = project_dir / "data"
materials = ("metal","paper", "plastic")

with (project_dir / "splits.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["image_path", "label", "split"])

    for material in materials:
        material_dir = data_dir / material
        image_paths = list(material_dir.glob("*.jpg"))
        rng.shuffle(image_paths) # Keep your existing split calculations here.
        num_images = len(image_paths)
        num_train = int(num_images * 0.7)
        num_val = int(num_images * 0.15)
        num_test = num_images - num_train - num_val

        train_paths = image_paths[:num_train]
        val_paths = image_paths[num_train:num_train + num_val]
        test_paths = image_paths[num_train + num_val:]

        for split, paths in (
        ("train", train_paths),
        ("val", val_paths),
        ("test", test_paths),
        ):
            for path in paths:
                relative_path = path.relative_to(project_dir).as_posix()
                writer.writerow([relative_path, material, split])


