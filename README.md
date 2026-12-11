# Pneumonia Detection from Chest X-rays (with Grad-CAM)

A deep learning model that classifies chest X-rays as **NORMAL** or **PNEUMONIA** and shows, with a Grad-CAM heatmap, which part of the lungs it based its decision on. Includes a web demo built with Gradio.

> Educational project, not a medical device.

## Highlights
- **Transfer learning:** ResNet-18 pretrained on ImageNet, fine-tuned on 5,216 pediatric chest X-rays
- **Class imbalance handled:** the data is about 3:1 pneumonia:normal, so the loss uses inverse-frequency class weights
- **Proper validation:** the dataset's own `val/` folder has only 16 images, so 15% of `train/` is held out instead
- **Explainability:** Grad-CAM written from scratch using forward/backward hooks
- **Medical-relevant metrics:** precision, recall (sensitivity), F1, ROC-AUC and a confusion matrix, not just accuracy
- **Web demo:** upload an X-ray and get the prediction plus heatmap

## Results
ResNet-18 trained for 10 epochs on CPU (about 9 minutes per epoch on 2 cores). The checkpoint with the lowest validation loss (epoch 7) is the one evaluated. Test set: 624 images (234 normal, 390 pneumonia), threshold 0.5.

| Metric | Value |
|---|---|
| Test accuracy | 83.3% (520 / 624) |
| Pneumonia recall (sensitivity) | 99.7% (389 / 390) |
| Normal recall (specificity) | 56.0% (131 / 234) |
| Pneumonia precision | 79.1% |
| Pneumonia F1 | 0.882 |
| ROC-AUC | 0.975 |
| Best validation accuracy (epoch 7) | 98.2% |

![Confusion matrix and ROC curve](outputs/evaluation.png)

**Reading the numbers.** The model almost never misses pneumonia (1 false negative), but it flags 103 of the 234 normal X-rays as pneumonia. Validation accuracy (98.2%) is much higher than test accuracy (83.3%) because the validation images come from the same `train/` folder, while the official test split is known to differ from it. The ROC-AUC of 0.975 shows the model still ranks the cases well, so most of the gap comes from the 0.5 threshold being too low for this test set. Choosing a threshold should be done on validation data, not on the test set.

### Training curves
![Training and validation loss and accuracy per epoch](outputs/training_curves.png)

Training loss keeps falling while validation loss bounces around after epoch 4, a sign of overfitting. That is why the best checkpoint by validation loss is kept rather than the last one.

### Grad-CAM example
![Grad-CAM on a normal and a pneumonia test X-ray](outputs/grad_cam_examples.png)

Two correctly classified test images. For the pneumonia case, the heatmap concentrates on the patient's right lung (left side of the image), where the opacity is. For the normal case, it spreads across the central chest. Part of the pneumonia heatmap also falls outside the body, a reminder that Grad-CAM is a sanity check, not a reliable localization.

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
└── scripts/
    ├── download_data.py     # get the dataset from the Hugging Face Hub
    ├── make_figures.py      # training curves + Grad-CAM figure for this README
    └── make_dummy_data.py   # tiny fake dataset for a quick pipeline check
```

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**Dataset:** [hf-vision/chest-xray-pneumonia](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia) on the Hugging Face Hub (the *Chest X-Ray Images (Pneumonia)* set, CC BY 4.0). Download it and write the image folders with:
```bash
python scripts/download_data.py
```
This creates `data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}` and resizes images to 256×256 grayscale to speed up training (`--size 0` keeps the originals). The Kaggle copy by Paul Mooney has the same folder layout and also works.

## Usage
The trained model from the results above is included as `models/best_model.pt` (45 MB), so `src.evaluate`, `src.predict` and the web demo work right after cloning, without training first.

```bash
python -m src.train --epochs 10          # saves models/best_model.pt
python -m src.evaluate                   # writes outputs/metrics.json + evaluation.png
python -m src.predict path/to/xray.jpeg  # prints prediction, saves Grad-CAM
python scripts/make_figures.py           # training curves + Grad-CAM figure
python app.py                            # web demo at http://127.0.0.1:7860
```
A GPU is recommended for training (e.g. free Google Colab: upload the repo, run the same commands). On CPU, one epoch takes about 9 minutes on 2 cores with the resized images; use `--epochs 3` to start.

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
