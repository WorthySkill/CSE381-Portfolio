"""Hugging Face Spaces demo: upload a leaf, get the likely disease and where the model looked."""
import gradio as gr

import net

HEAD, CLASSES = net.Head.load("head.npz")
MODEL = net.backbone()


def predict(img):
    if img is None:
        return None, None
    p = HEAD.prob(net.embed(MODEL, [img]))[0]
    heat, _ = net.occlusion_map(MODEL, HEAD, img, int(p.argmax()))
    return {c: float(v) for c, v in zip(CLASSES, p)}, net.heat_overlay(img, heat)[:, :, ::-1]


demo = gr.Interface(predict, gr.Image(type="numpy", label="Tomato leaf"), [gr.Label(num_top_classes=3, label="Likely class"), gr.Image(label="Evidence (bright = matters most)")],
                    title="Tomato leaf disease classifier", description="Student project trained on PlantVillage lab photos. Not a substitute for an agronomist.", flagging_mode="never")

if __name__ == "__main__":
    demo.launch()
