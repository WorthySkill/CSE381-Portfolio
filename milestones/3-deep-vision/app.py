"""Hugging Face Spaces demo: upload a flower, see the prediction and the evidence."""
import gradio as gr

import net

HEAD, CLASSES = net.Head.load("flowers.npz")
MODEL = net.backbone()


def predict(img):
    if img is None:
        return None, None
    p = HEAD.prob(net.embed(MODEL, [img], 224))[0]
    heat, _ = net.occlusion_map(MODEL, HEAD, img, int(p.argmax()), 224, 56, 28)
    return {c: float(v) for c, v in zip(CLASSES, p)}, net.heat_overlay(img, heat)[:, :, ::-1]


demo = gr.Interface(predict, gr.Image(type="numpy", label="Flower photo"), [gr.Label(num_top_classes=3, label="Prediction"), gr.Image(label="Where the model looked")],
                    title="Which flower is this?", description="MobileNetV2 features with a small trained head, 17 species.", flagging_mode="never")

if __name__ == "__main__":
    demo.launch()
