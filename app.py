"""Gradio web demo. Usage:  python app.py   (then open http://127.0.0.1:7860)"""
import gradio as gr

from src import config as C
from src.gradcam import GradCAM
from src.model import load_model
from src.predict import predict

model = load_model(C.MODEL_DIR / "best_model.pt")
cam = GradCAM(model)


def run(image):
    if image is None:
        return None, None
    return predict(image, model, cam)


demo = gr.Interface(
    fn=run,
    inputs=gr.Image(type="pil", label="Chest X-ray"),
    outputs=[gr.Label(num_top_classes=2, label="Prediction"),
             gr.Image(type="pil", label="Grad-CAM (regions the model focused on)")],
    title="Pneumonia Detection from Chest X-rays",
    description="ResNet-18 fine-tuned on pediatric chest X-rays, with Grad-CAM explanations. "
                "Educational project — not a medical device.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
