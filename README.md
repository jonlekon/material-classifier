# Material Classifier

A small PyTorch convolutional neural network that classifies photos of individual objects as **metal**, **paper**, or **plastic**. The project explores two questions: how much the CNN improves over a majority-class baseline, and how its predictions change when the same images are given a warmer color cast.

## Results

The final model used 25% warm-color augmentation during training. It was trained for three epochs with seed 42, then evaluated on 225 held-out images in their original form and with a simulated warm shift.

| Test condition | Paper-only baseline | CNN |
|---|---:|---:|
| Original images | 40.0% (90/225) | **51.1% (115/225)** |
| Simulated warm shift | 40.0% (90/225) | **56.0% (126/225)** |

The baseline always predicts paper, the most frequent class in the training set.

## Dataset

The project uses the metal, paper, and plastic classes from [TrashNet](https://github.com/garythung/trashnet), collected by Gary Thung and Mindy Yang. The images show objects photographed against a white background.

| Class | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Metal | 287 | 61 | 62 | 410 |
| Paper | 415 | 89 | 90 | 594 |
| Plastic | 337 | 72 | 73 | 482 |
| **Total** | **1,039** | **222** | **225** | **1,486** |

The split is stratified by material and recorded in `splits.csv` as relative image paths, class labels, and split assignments. The split script uses seed 42.

## Model and experiment

Images are converted to RGB and resized to 128 × 128. The CNN uses two convolutional layers with 16 and 32 output channels, ReLU activations, max pooling, adaptive average pooling to a 4 × 4 grid, and a linear layer that returns three logits. Training uses cross-entropy loss and Adam with a learning rate of 0.001 and a batch size of 16.

The lighting experiment started with a validation error analysis. I compared the original validation images with copies whose red, green, and blue channels were scaled by 1.10, 1.00, and 0.85, respectively. During training, the same type of shift was applied at random strengths to a subset of images. I compared augmentation probabilities of 0%, 25%, and 50% across two seeds, using the same data split throughout.

| Training augmentation | Mean original validation accuracy | Mean warm-shifted validation accuracy |
|---|---:|---:|
| 0% | **59.5%** | 43.7% |
| 25% | 55.9% | **53.4%** |
| 50% | 54.5% | 51.6% |

I chose 25% because it gave the best average when the two validation conditions were weighted equally. Metal remained difficult under the warm shift. This experiment measures sensitivity to a specific synthetic color change on TrashNet. Paired photos under different real lighting would help assess how well the result transfers.

## Run locally

From the project directory, set up a CPU environment in Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install Pillow
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Download the [TrashNet resized image archive](https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip), extract it, and copy the three class folders so the JPG files sit directly inside `data/metal/`, `data/paper/`, and `data/plastic/`.

```powershell
.\.venv\Scripts\python.exe src\inspect_data.py
.\.venv\Scripts\python.exe src\baseline.py
.\.venv\Scripts\python.exe src\train.py
```

Use the existing `splits.csv` to reproduce the experiment. If the file is missing, generate it first with `.\.venv\Scripts\python.exe src\create_split.py`. The training script reports validation metrics after each epoch and evaluates the test split after the final epoch.

## Code layout

| File | Purpose |
|---|---|
| `src/inspect_data.py` | Check class folders and count images |
| `src/create_split.py` | Create the train, validation, and test assignments |
| `src/baseline.py` | Evaluate the majority-class baseline on validation images |
| `src/dataset.py` | Read split assignments and convert images to tensors |
| `src/model.py` | Define the CNN |
| `src/train.py` | Train the model and evaluate both image conditions |
| `splits.csv` | Store the fixed split assignments |
