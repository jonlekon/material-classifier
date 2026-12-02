#inspects the data. Conuts the number of pictures per material
from pathlib import Path

project_dir = Path(__file__).resolve().parents[1]
data_dir = project_dir / "data"
materials = ("metal","paper", "plastic")
total = 0
for material in materials:
    material_dir = data_dir / material
    num_pics = len(list(material_dir.glob("*.jpg")))
    total += num_pics
    print(f"{material}: {num_pics} pictures")
print(f"Total pictures: {total}")
