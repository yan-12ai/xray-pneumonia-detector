# Pneumonia Detection from Chest X-rays (with Grad-CAM)

A deep learning model that classifies chest X-rays as **NORMAL** or **PNEUMONIA** and shows, with a Grad-CAM heatmap, which part of the lungs it based its decision on. Includes a web demo built with Gradio.

> Educational project, not a medical device.

## Highlights
- **Transfer learning:** ResNet-18 pretrained on ImageNet, fine-tuned on ~5,000 pediatric chest X-rays
- **Class imbalance handled:** the data is about 3:1 pneumonia:normal, so the loss uses inverse-frequency class weights
- **Proper validation:** the dataset's own `val/` folder has only 16 images, so 15% of `train/` is held out instead
- **Explainability:** Grad-CAM written from scratch using forward/backward hooks
- **Medical-relevant metrics:** precision, recall (sensitivity), F1, ROC-AUC and a confusion matrix, not just accuracy
- **Web demo:** upload an X-ray and get the prediction plus heatmap

## Results
_Fill in after training on the real dataset (from `outputs/metrics.json`):_

| Metric | Value |
|---|---|
| Test accuracy | – |
| Pneumonia recall (sensitivity) | – |
| Normal recall (specificity) | – |
| ROC-AUC | – |

![Evaluation](outputs/evaluation.png)

## Project structure
```
├── app.py                   # Gradio web demo
├── src/
│   ├── config.py            # paths and hyperparameters
│   ├── dataset.py           # transforms, train/val split, class weights
│   ├── model.py             # ResNet-18 with a 2-class head
│   ├── train.py             # training loop, early stopping, LR scheduling
│   ├── evaluate.py          # test metrics, confusion matrix, ROC curve
│   ├── gradcam.py           # Grad-CAM implementation
│   └── predict.py           # predict one image and save the heatmap
└── scripts/make_dummy_data.py   # tiny fake dataset for a quick pipeline check
```

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**Dataset:** download *Chest X-Ray Images (Pneumonia)* by Paul Mooney from Kaggle and unzip it so the folders are:
```
data/chest_xray/train/NORMAL, train/PNEUMONIA
data/chest_xray/test/NORMAL,  test/PNEUMONIA
```

## Usage
```bash
python -m src.train --epochs 10          # saves models/best_model.pt
python -m src.evaluate                   # writes outputs/metrics.json + evaluation.png
python -m src.predict path/to/xray.jpeg  # prints prediction, saves Grad-CAM
python app.py                            # web demo at http://127.0.0.1:7860
```
A GPU is recommended for training (e.g. free Google Colab: upload the repo, run the same commands). On CPU, use `--epochs 3` to start.

Quick pipeline check without the real data:
```bash
python scripts/make_dummy_data.py
python -m src.train --data data/dummy --epochs 2 --no-pretrained --workers 0
```

## How it works
1. **Preprocessing:** images are converted to 3-channel grayscale, resized to 224×224 and normalized with ImageNet statistics. Training uses light augmentation (small rotations, crops, brightness/contrast) and no flips, since anatomy is not symmetric.
2. **Model:** ResNet-18's final layer is replaced with Dropout + Linear(512 → 2). All layers are fine-tuned with AdamW (lr 1e-4).
3. **Training:** weighted cross-entropy, LR halved when validation loss plateaus, early stopping after 4 epochs without improvement; the best checkpoint by validation loss is kept.
4. **Grad-CAM:** the gradients of the predicted class score are averaged over each feature map of the last conv block (`layer4`), giving a weight per map; the weighted sum, after ReLU and upsampling, is the heatmap.

## Limitations
- Pediatric X-rays from a single hospital, so the model may not generalize to adults or other scanners.
- Only a binary label; bacterial vs viral pneumonia is not separated.
- The test set is also imbalanced, so look at recall and AUC alongside accuracy.

## Tech stack
Python · PyTorch · torchvision · scikit-learn · Matplotlib · Gradio
