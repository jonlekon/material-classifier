# loads the imageds from the split csv files and creates a dataset object

import csv

from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

class MaterialDataset(Dataset):

    def __init__(self , split):
        # read splits.csv and save the matching rows in self.rows
        self.project_dir = Path(__file__).resolve().parents[1]
        csv_path = self.project_dir / "splits.csv"

        with csv_path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
            self.rows = [row for row in rows if row["split"] == split]
            self.label_to_id = {"metal": 0, "paper": 1, "plastic": 2}
            
            self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            ])


    def __len__(self):
        return len(self.rows)
    
    def __getitem__(self, index):
        # get the row at the given index
        row = self.rows[index]
        # load the image from the path in that row
        image_path = self.project_dir / row["image_path"]
        # convert it to RGB and apply the transforms
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        
        image_tensor = self.transform(image)
        label_id = self.label_to_id[row["label"]]
        # return the image_tensor and the label
        return image_tensor, label_id
   

if __name__ == "__main__":
    train_dataset = MaterialDataset("train")
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    images, labels = next(iter(train_loader))
    print("Images:", images.shape, images.dtype)
    print("Labels:", labels.shape, labels.dtype)
    print("First batch labels:", labels.tolist())



#unpack image and label from the first row of the training set
#image, label = train_dataset[0]
#print(image.shape, label)
