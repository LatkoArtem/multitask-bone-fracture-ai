"""
FracDetect AI: finds and outlines bone fractures in an X-ray.
Gradio web page for the two-stage pipeline. Coursework, not a medical device.

    python app.py
    python app.py --classifier notebooks/classifier_with_healthy.pth

Without weights in notebooks/ it starts as a demo with random answers. The port is GRADIO_SERVER_PORT, 7860 by default.
"""
import argparse
from html import escape
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image

from src.pipeline import CascadePipeline

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / 'notebooks'
HINT = 'Choose an image and press Analyze'
COURSEWORK_CLASSIFIER = 'multitask_classifier.pth'


def find_segmenter():
    """The newest checkpoint: v5_best, v5, v4_best and so on."""
    for v in range(5, 1, -1):
        for suffix in ('_best', ''):
            path = NOTEBOOKS / f'fracture_segmenter_v{v}{suffix}.pth'
            if path.exists():
                return path
    return None


# ── images ────────────────────────────────────────────────────────────────
def to_rgb(image: Image.Image) -> np.ndarray:
    """8-bit RGB. X-rays are often saved with 16 bits, and PIL would turn those into a white picture."""
    if image.mode.startswith(('I', 'F')):
        a = np.asarray(image, dtype=np.float32)
        a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6) * 255
        image = Image.fromarray(a.astype(np.uint8))
    return np.array(image.convert('RGB'))


def overlay(img_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Half-transparent red over the marked area and a bright border around it."""
    out = img_rgb.astype(np.float32)
    m = mask.astype(bool)
    out[m] = out[m] * 0.55 + np.array([220, 38, 38], np.float32) * 0.45
    border = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2).astype(bool) & ~m
    out[border] = [255, 60, 60]
    return out.astype(np.uint8)


# ── HTML ──────────────────────────────────────────────────────────────────
def bar(label: str, prob: float, color: str) -> str:
    return f"""
    <div style="display:flex;align-items:center;gap:12px;font-size:14px;margin-top:6px;">
      <span style="width:74px;color:#cbd5e1;">{escape(label)}</span>
      <div style="flex:1;background:#1e293b;border-radius:4px;height:8px;overflow:hidden;">
        <div style="width:{prob:.0%};height:100%;background:{color};"></div>
      </div>
      <span style="width:44px;text-align:right;color:#cbd5e1;">{prob:.0%}</span>
    </div>"""


def empty_html(msg: str) -> str:
    return f'<div style="padding:60px 0;text-align:center;color:#94a3b8;font-size:15px;">{escape(msg)}</div>'


def results_html(r: dict) -> str:
    broken = r['is_fractured']
    color = '#f87171' if broken else '#4ade80'
    if not broken:
        note = 'The second model did not run.'
    elif r['mask'].any():
        note = f"The second model marked {r['mask'].mean():.1%} of the picture."
    else:
        note = 'The second model found no place to mark.'
    box = 'background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:14px 18px;margin-bottom:12px;'
    return f"""
    <div style="color:#e2e8f0;">
      <div style="{box}border-color:{color};">
        <div style="font-size:18px;font-weight:700;color:{color};">
          {'The model says: fracture' if broken else 'The model says: no fracture'}</div>
        <div style="font-size:14px;color:#cbd5e1;margin-top:4px;">{note}</div>
        {bar('Fracture', r['fracture_prob'], color)}
      </div>
      <div style="{box}">
        <div style="font-size:16px;font-weight:600;color:#38bdf8;">Bone: {escape(r['bone_type'])}</div>
        {''.join(bar(name, p, '#38bdf8') for name, p in r['bone_probs'].items())}
      </div>
    </div>"""


def warning_html(pipeline: CascadePipeline, classifier_name: str) -> str:
    text = '<b>Not a medical device.</b> Do not use it to decide anything about a real injury.'
    if not pipeline.trained:
        text += ' <b>Demo without trained models:</b> the weights are random, so the answers mean nothing.'
    elif classifier_name == COURSEWORK_CLASSIFIER:
        text += ' The first model was trained on fractured images only, so it calls every image broken.'
    return f'<div id="warning" role="note">{text}</div>'


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, #root {
    background: #020617 !important;
    min-height: 100vh !important;
    margin: 0 !important;
    padding: 0 !important;
}

body, .gradio-container {
    background: #020617 !important;
    font-family: 'Inter', sans-serif !important;
}

.gradio-container {
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 auto !important;
    min-height: 100vh !important;
    background: #020617 !important;
}

/* Gradio inner wrappers */
.main, .wrap, .contain,
div.svelte-1gfkfd6,
.app, .page,
.gradio-container > div,
section.svelte-vt1mxs,
div.svelte-vt1mxs {
    background: #020617 !important;
}

/* Gradio default light panel overrides */
:root {
    --body-background-fill: #020617 !important;
    --background-fill-primary: #020617 !important;
    --background-fill-secondary: #020617 !important;
    --panel-background-fill: #020617 !important;
    --block-background-fill: #020617 !important;
    --border-color-primary: #1e293b !important;
}

/* header */
#header {
    text-align: center;
    padding: 32px 0 24px;
    border-bottom: 1px solid #1e293b;
    margin-bottom: 28px;
}
#header h1 {
    font-size: 28px;
    font-weight: 800;
    color: #f1f5f9;
    margin: 0 0 6px;
    letter-spacing: -0.5px;
}
#header p {
    font-size: 14px;
    color: #94a3b8;
    margin: 0;
}

/* panels */
.panel {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 20px;
}

/* result image */
#result-img img {
    border-radius: 10px;
    border: 1px solid #1e293b;
}

/* analyze button */
#analyze-btn {
    background: linear-gradient(135deg, #0d9488, #0891b2) !important;
    border: none !important;
    color: white !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    border-radius: 10px !important;
    padding: 12px !important;
    letter-spacing: .3px !important;
    transition: opacity .2s !important;
}
#analyze-btn:hover { opacity: .88 !important; }

#warning {
    background: #422006;
    border: 1px solid #f59e0b;
    border-radius: 10px;
    color: #fde68a;
    font-size: 14px;
    line-height: 1.5;
    padding: 12px 16px;
}
#warning b { color: inherit !important; }  /* Gradio makes bold text dark in the light theme */

/* hide default gradio branding */
footer { display: none !important; }
"""


# ── Gradio layout ─────────────────────────────────────────────────────────
def build(pipeline: CascadePipeline, classifier_name: str = '', segmenter_name: str = '') -> gr.Blocks:
    def analyze(image):
        if image is None:
            return None, empty_html('Choose an image first')
        img_rgb = to_rgb(image)
        r = pipeline.predict(img_rgb)
        return Image.fromarray(img_rgb if r['mask'] is None else overlay(img_rgb, r['mask'])), results_html(r)

    models = f'{classifier_name} and {segmenter_name}' if pipeline.trained else 'random weights'
    with gr.Blocks(title='FracDetect AI', analytics_enabled=False) as demo:
        gr.HTML(f"""
        <div id="header">
          <h1>FracDetect AI</h1>
          <p>Looks for a bone fracture in an X-ray and outlines it. University coursework.</p>
          <p>Models: {escape(models)}</p>
        </div>""")
        gr.HTML(warning_html(pipeline, classifier_name))
        with gr.Row():
            with gr.Column(elem_classes='panel'):
                # image_mode=None: to_rgb() has to see the 16-bit original
                img_input = gr.Image(type='pil', image_mode=None, sources=['upload', 'clipboard'], label='X-ray', height=400)
                btn = gr.Button('Analyze', elem_id='analyze-btn')
                gr.Examples([str(ROOT / 'examples/drawn-broken.png'), str(ROOT / 'examples/drawn-whole.png')],
                            inputs=img_input, label='Drawn examples, not real X-rays')
            with gr.Column(elem_classes='panel'):
                img_output = gr.Image(type='pil', label='Result', elem_id='result-img', height=400,
                                      buttons=['download', 'fullscreen'],  # no button that uploads the picture elsewhere
                                      alt_text='The X-ray with the suspected fracture marked in red')
                html_output = gr.HTML(empty_html(HINT))
        run = btn.click(analyze, img_input, [img_output, html_output])
        # The answer for the previous image must not stay beside a new one, even if it is still being worked out.
        img_input.change(lambda: (None, empty_html(HINT)), None, [img_output, html_output],
                         cancels=run, queue=False, api_name='clear')
    return demo


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--classifier', type=Path, help='default: the coursework one from download.py')
    a.add_argument('--segmenter', type=Path, help='default: the newest one in notebooks/')
    args = a.parse_args()
    for path in (args.classifier, args.segmenter):
        if path and not path.exists():
            a.error(f'{path} not found')
    classifier = args.classifier or NOTEBOOKS / COURSEWORK_CLASSIFIER
    segmenter = args.segmenter or find_segmenter()
    if classifier.exists() and segmenter:
        demo = build(CascadePipeline(classifier, segmenter), classifier.name, segmenter.name)
    else:
        print('No trained models in notebooks/, starting a demo with random answers. To get them: python download.py')
        torch.manual_seed(0)
        demo = build(CascadePipeline())
    demo.launch(css=CSS)


if __name__ == '__main__':
    main()
