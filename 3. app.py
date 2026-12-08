import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "leaf_disease_model.keras"
CLASSES_PATH = "classes.txt"
IMG_SIZE = (160, 160)

model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASSES_PATH, "r") as f:
    class_names = [line.strip() for line in f if line.strip()]

def scan_leaf(image):
    if image is None:
        return {}
    img = Image.fromarray(image).convert("RGB").resize(IMG_SIZE)
    img_array = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
    preds = model.predict(img_array, verbose=0)[0]
    return {class_names[i]: float(preds[i]) for i in range(len(class_names))}

demo = gr.Interface(
    fn=scan_leaf,
    inputs=gr.Image(sources=["webcam", "upload"], label="Scan a Leaf"),
    outputs=gr.Label(num_top_classes=3, label="Predicted Condition"),
    title="Leaf Disease Scanner",
    description="MobileNetV2-based leaf condition classifier trained on 15 PlantVillage classes (tomato, potato, bell pepper)."
)

if __name__ == "__main__":
    demo.launch()
  
