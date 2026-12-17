<div align="center">

# 🩻 Pneumonia Detection from Chest X-rays

**A ResNet-18 model that labels chest X-rays as NORMAL or PNEUMONIA, with Grad-CAM heatmaps that show where it looked.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-F97316?style=flat-square)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.975-2ea44f?style=flat-square)

<img src="outputs/grad_cam_examples.png" alt="Grad-CAM heatmaps on a normal and a pneumonia X-ray" width="750">

</div>

> This is a student project for learning. It is not a medical tool.

I wanted a computer vision project where accuracy alone isn't enough, and medical images are a good example: missing a sick patient is much worse than a false alarm. So along with training the model, I spent a lot of time on the right metrics and on Grad-CAM, which shows which part of the image the model based its answer on. There's also a small web demo where you can upload an X-ray.

## What I did

- Started from a **ResNet-18 pretrained on ImageNet** and fine-tuned it on 5,216 chest X-rays of children
- The data has about 3 pneumonia images for every normal one, so I **weighted the loss** to stop the model from just guessing pneumonia
- The dataset's own validation folder only has 16 images, which is too few, so I **held out 15% of the training set** for validation instead
- Wrote **Grad-CAM myself** using PyTorch forward and backward hooks
- Measured **recall, precision, F1, ROC-AUC and a confusion matrix**, not just accuracy
- Built a **Gradio web demo**: upload an X-ray, get the prediction and the heatmap

## Results

I trained for 10 epochs on a CPU (about 9 minutes per epoch on 2 cores) and kept the checkpoint with the lowest validation loss, which was epoch 7. The test set has 624 images (234 normal, 390 pneumonia), and I used a threshold of 0.5.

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

**What these numbers mean.** The model almost never misses pneumonia (only 1 missed case), but it calls 103 of the 234 normal X-rays pneumonia. Validation accuracy (98.2%) is a lot higher than test accuracy (83.3%) because my validation images come from the same folder as the training images, while the official test set is known to be a bit different. The ROC-AUC of 0.975 shows the model still ranks cases well, so most of the gap is because 0.5 is too low a threshold for this test set. The right way to fix that is to choose the threshold on validation data, not by tuning it on the test set.

### Training curves

![Training and validation loss and accuracy per epoch](outputs/training_curves.png)

Training loss keeps going down, but validation loss starts jumping around after epoch 4. That's overfitting, and it's why I keep the best checkpoint instead of the last one.

### What Grad-CAM shows

In the heatmaps at the top (two test images the model got right), the pneumonia case lights up the patient's right lung (the left side of the image), which is where the cloudy area is. For the normal X-ray the heat is spread across the middle of the chest. Part of the pneumonia heatmap also lands outside the body, which is a good reminder that Grad-CAM is a sanity check, not a precise way to locate a problem.

## Project structure

```
├── app.py                   # Gradio web demo
├── src/
│   ├── config.py            # paths and settings
│   ├── dataset.py           # image transforms, train/val split, class weights
│   ├── model.py             # ResNet-18 with a 2-class output
│   ├── train.py             # training loop, early stopping, learning rate schedule
│   ├── evaluate.py          # test metrics, confusion matrix, ROC curve
│   ├── gradcam.py           # Grad-CAM
│   └── predict.py           # predict one image and save its heatmap
└── scripts/
    ├── download_data.py     # downloads the dataset from Hugging Face
    ├── make_figures.py      # the charts in this README
    └── make_dummy_data.py   # a tiny fake dataset to test the pipeline quickly
```

## Setting it up

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**Dataset:** [hf-vision/chest-xray-pneumonia](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia) on Hugging Face (the *Chest X-Ray Images (Pneumonia)* dataset, CC BY 4.0). To download it:

```bash
python scripts/download_data.py
```

This creates `data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}` and shrinks the images to 256×256 grayscale so training is faster (`--size 0` keeps the originals). The Kaggle copy by Paul Mooney has the same folders and works too.

## Using it

The trained model is in the repo as `models/best_model.pt` (45 MB), so you can evaluate, predict and run the demo straight after cloning, without training anything.

```bash
python -m src.train --epochs 10          # saves models/best_model.pt
python -m src.evaluate                   # writes outputs/metrics.json + evaluation.png
python -m src.predict path/to/xray.jpeg  # prints the prediction, saves a Grad-CAM image
python scripts/make_figures.py           # training curves + Grad-CAM figure
python app.py                            # web demo at http://127.0.0.1:7860
```

A GPU helps a lot for training. Free Google Colab works: upload the repo and run the same commands. On a CPU, one epoch takes about 9 minutes on 2 cores, so try `--epochs 3` first.

To check the pipeline works without downloading the real data:

```bash
python scripts/make_dummy_data.py
python -m src.train --data data/dummy --epochs 2 --no-pretrained --workers 0
```

## How it works

1. **Preparing images.** Each X-ray becomes a 3-channel grayscale image, resized to 224×224 and normalized the same way as ImageNet. During training I add small random rotations, crops and brightness/contrast changes. I don't flip the images, because a chest isn't symmetrical (the heart is on one side).
2. **Model.** I swapped ResNet-18's last layer for Dropout + Linear(512 → 2) and fine-tuned every layer with AdamW (learning rate 1e-4).
3. **Training.** Weighted cross-entropy loss, the learning rate halves when validation loss stops improving, and training stops early after 4 epochs with no improvement.
4. **Grad-CAM.** I take the gradients of the predicted class with respect to the last block of feature maps (`layer4`), average them to get one weight per feature map, and add up the weighted maps. After a ReLU and resizing to the image size, that's the heatmap.

## Limitations

- All the X-rays are of children from one hospital, so the model might not work well on adults or other X-ray machines.
- It only says pneumonia or not. It doesn't tell bacterial and viral pneumonia apart.
- The test set is unbalanced too, so recall and AUC tell you more than accuracy.
