"""Interactive ISP: upload a photo (turned into a simulated sensor mosaic) or use the bundled RAW."""
import gradio as gr
import numpy as np

import isp
from main import sample

RAW, META, CAMERA = sample()


def develop(photo, stage, exposure, g, red, blue, demosaic):
    if photo is None:
        raw, kw = RAW, dict(META)
        kw["gains"] = kw["gains"] * np.array([red, 1, blue])
    else:
        photo = photo[: photo.shape[0] // 2 * 2, : photo.shape[1] // 2 * 2, :3]
        lin = (photo.astype(np.float32) / 255) ** 2.2
        # A sensor sees daylight with weak red and blue, so undo a typical white balance.
        raw = isp.mosaic(lin * np.float32([0.5, 1, 0.65])) * 4095
        kw = dict(gains=np.array([2.0 * red, 1, blue / 0.65]))
    out = isp.run(raw, exposure=exposure, g=g, edge=demosaic == "Edge-aware", **kw)
    i = int(stage) - 1
    return out[i], isp.STAGES[i], (CAMERA if photo is None else photo)


with gr.Blocks(title="Build your own ISP") as demo:
    gr.Markdown("# Build your own ISP\nMove the stage slider to follow the light from sensor to photo. Leave the upload empty to use a real RAW file shot by NASA from the space station.")
    with gr.Row():
        with gr.Column(scale=1):
            photo = gr.Image(label="Optional photo", type="numpy")
            stage = gr.Slider(1, 6, 6, step=1, label="Pipeline stage")
            exposure = gr.Slider(0.3, 4, 1.4, label="Exposure")
            g = gr.Slider(1, 3, 2.2, label="Gamma")
            red, blue = gr.Slider(0.4, 2, 1, label="Red gain"), gr.Slider(0.4, 2, 1, label="Blue gain")
            dem = gr.Radio(["Edge-aware", "Bilinear"], value="Edge-aware", label="Demosaic")
        with gr.Column(scale=2):
            name = gr.Textbox(label="Stage")
            out = gr.Image(label="Output")
            ref = gr.Image(label="Reference JPEG")
    inputs = [photo, stage, exposure, g, red, blue, dem]
    for c in inputs:
        c.change(develop, inputs, [out, name, ref], show_progress="hidden")
    demo.load(develop, inputs, [out, name, ref])

if __name__ == "__main__":
    demo.launch()
