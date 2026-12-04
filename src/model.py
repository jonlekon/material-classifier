from torch import nn

# define class Material Convolutional Neural Network (CNN) that inherits from nn.Module

class MaterialCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4,4)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 3)
        )

    def forward(self, images):
        return self.layers(images)

# run real batch through it

if __name__ == "__main__":
    import torch
    from torch.utils.data import DataLoader

    from dataset import MaterialDataset

    train_loader = DataLoader(MaterialDataset("train"), batch_size=16, shuffle=True)
    images, labels = next(iter(train_loader))
    model = MaterialCNN()

    with torch.no_grad():
        scores = model(images)
        probabilities = torch.softmax(scores, dim=1)
        predictions = probabilities.argmax(dim=1)
        loss = nn.CrossEntropyLoss()(scores, labels)

    print("First image probabilities:", probabilities[0])
    print("First row sums to:", probabilities[0].sum().item())
    print("First prediction and true label:", predictions[0].item(), labels[0].item())
    print("Batch loss:", loss.item())

   