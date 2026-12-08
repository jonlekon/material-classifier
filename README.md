# Material Classifier

A computer vision prototype for sorting everyday recyclables by material. Upload a photo of a single object, such as a drinks can, a sheet of paper, or a plastic bottle. The app predicts **metal**, **paper**, or **plastic** and shows a score for each class.[^ki]

[Run the app locally](#predict-in-the-browser)

![Material Classifier app with a photo upload, image preview, and prediction scores](docs/material-classifier-demo.png)


The project compares a custom CNN with a fine-tuned ResNet-18 and measures how each model responds to a simulated warm color cast.

## Results

### Validation comparison

All rows use seed 42 and the same 222 validation images. Mean macro-F1 weights the original and warm-shifted conditions equally.

| Model | Original accuracy | Warm-shifted accuracy | Mean macro-F1 | Warm-shifted metal recall |
|---|---:|---:|---:|---:|
| Custom CNN, best extended-training checkpoint | 71.6% | 64.4% | 0.6674 | 31/61 |
| ResNet-18, frozen backbone | 92.3% | 91.9% | 0.9182 | 56/61 |
| ResNet-18, fine-tuned last block | **98.6%** | **98.2%** | **0.9835** | **61/61** |

The selected ResNet-18 checkpoint came from fine-tuning epoch 5. All of its remaining validation errors involved plastic images predicted as paper or metal.

### Held-out test results

The custom CNN results below are from the initial three-epoch model with 25% warm augmentation and seed 42. The ResNet-18 results are from the selected fine-tuned checkpoint.

| Test condition | Paper-only baseline | Custom CNN | Fine-tuned ResNet-18 |
|---|---:|---:|---:|
| Original images | 40.0% (90/225) | 51.1% (115/225) | Pending |
| Simulated warm shift | 40.0% (90/225) | 56.0% (126/225) | **93.8% (211/225)** |

The baseline always predicts paper, the most frequent class in the training set.

ResNet-18 achieved **0.9336 macro-F1 under the simulated warm shift** and **0.9291 mean test macro-F1** across both conditions. Warm-shifted recall was **90.3% for metal (56/62)**, **97.8% for paper (88/90)**, and **91.8% for plastic (67/73)**.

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

I chose 25% because it gave the best average when the two validation conditions were weighted equally. I then used the same warm augmentation for transfer learning. I trained ResNet-18's new three-class head with the backbone frozen, then fine-tuned the last residual block and the head together from the best head checkpoint.

The experiment measures sensitivity to a specific synthetic color change on TrashNet. Paired photos under different real lighting would help assess how well the result transfers.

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

### Train and evaluate ResNet-18

```powershell
.\.venv\Scripts\python.exe src\train_resnet18.py --seed 42
.\.venv\Scripts\python.exe src\evaluate_resnet18.py
```

The first command trains the head and then fine-tunes the last residual block. The evaluation command loads `resnet18_finetuned_seed42.pt` from the project root and runs inference on the test split.

### Predict in the browser

Install Streamlit once with `.\.venv\Scripts\python.exe -m pip install streamlit`. Keep `resnet18_finetuned_seed42.pt` in the project root and double-click `launch_app.bat`. The app opens locally in your browser and accepts a photo of one object.

## Code layout

| File | Purpose |
|---|---|
| `src/inspect_data.py` | Check class folders and count images |
| `src/create_split.py` | Create the train, validation, and test assignments |
| `src/baseline.py` | Evaluate the majority-class baseline on validation images |
| `src/dataset.py` | Read split assignments and convert images to tensors |
| `src/model.py` | Define the CNN |
| `src/train.py` | Train the model and evaluate both image conditions |
| `src/train_augmented.py` | Compare augmentation strategies and train with early stopping |
| `src/train_resnet18.py` | Train the ResNet-18 head and fine-tune the last block |
| `src/evaluate_resnet18.py` | Score a saved ResNet-18 on the held-out test images |
| `src/predict.py` | Run custom CNN predictions from the command line and share inference helpers |
| `src/app.py` | Classify uploaded photos with ResNet-18 |
| `launch_app.bat` | Start the local browser app on Windows |
| `splits.csv` | Store the fixed split assignments |

[^ki]: Dieses Projekt entstand mit Unterstützung von ChatGPT bei der Implementierung, Fehlersuche und Dokumentation. Ich habe die Experimente lokal ausgeführt, die Ergebnisse geprüft und die Vorhersagefehler anhand der Referenzbilder untersucht.
