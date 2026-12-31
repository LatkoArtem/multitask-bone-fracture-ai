"""
FracDetect: looks for a bone fracture in an X-ray and marks the place.
Gradio web page for the two-stage pipeline. Study project, not a medical device.

    python app.py
    python app.py --classifier notebooks/multitask_classifier.pth

The second version of the classifier is used by default, the second line runs the coursework one. Without weights in notebooks/ it starts as a demo with random answers. The port is GRADIO_SERVER_PORT, 7860 by default.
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
COURSEWORK_CLASSIFIER, SECOND_VERSION = 'multitask_classifier.pth', 'fracture_ensemble.pth'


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
SAID = {'fracture': 'The model says: fracture', 'healthy': 'The model says: no fracture seen',
        'unsure': 'The model is not sure, a doctor has to look'}


def bar(label: str, prob: float, limits=()) -> str:
    marks = ''.join(f'<u style="left:{x:.0%}" title="limit {x:.0%}"></u>' for x in limits)
    return f'<div class="bar"><span>{escape(label)}</span><i><b style="width:{prob:.0%}"></b>{marks}</i><span>{prob:.0%}</span></div>'


def empty_html(msg: str) -> str:
    return f'<div class="empty">{escape(msg)}</div>'


def results_html(r: dict, limits=None) -> str:
    said = r['verdict']
    if said == 'healthy':
        note = 'The second model, the one that marks the place, did not run.'
    elif r['mask'].any():
        note = f"The second model marked {r['mask'].mean():.1%} of the picture."
    else:
        note = 'The second model found no place to mark.'
    if limits:
        note += f' Below {limits[0]:.0%} the answer is "no fracture seen", from {limits[1]:.0%} it is "fracture", between them "not sure".'
    return f"""
    <div class="said {said}"><h3>{SAID[said]}</h3>{bar('Fracture', r['fracture_prob'], limits or (0.5,))}<p>{note}</p></div>
    <div class="said"><h3>Part of the body: {escape(r['bone_type'])}</h3>{''.join(bar(name, p) for name, p in r['bone_probs'].items())}</div>"""


def warning_html(pipeline: CascadePipeline, classifier_name: str) -> str:
    text = '<b>Not a medical device.</b> Do not use it to decide anything about a real injury.'
    if not pipeline.trained:
        text += ' <b>Demo without trained models:</b> the weights are random, so the answers mean nothing.'
    elif classifier_name == COURSEWORK_CLASSIFIER:
        text += ' This is the coursework classifier: it was trained on fractured images only, so it calls every image broken.'
    return f'<div id="warning" role="note">{text}</div>'


CSS = """
.gradio-container { width: 100% !important; max-width: 1240px !important; margin: 0 auto !important; }
footer { display: none !important; }
#header h1 { font-size: 26px; font-weight: 700; letter-spacing: -.01em; margin: 12px 0 4px; }
#header p { color: #43555f; margin: 0; }
#warning { background: #f8ecc9; color: #5c3e00; border-radius: 6px; font-size: 15px; line-height: 1.5; padding: 10px 14px; }
#warning b { color: inherit !important; }  /* Gradio makes bold text dark in the light theme */
.empty { padding: 48px 0; text-align: center; color: #5b6d78; }
.said { background: #fff; border: 1px solid #d5dde3; border-radius: 6px; padding: 14px 18px; margin-bottom: 12px; color: #12232d; --c: #0b5a72; }
.said.fracture { --c: #a3271b; } .said.unsure { --c: #7a5200; } .said.healthy { --c: #17644c; }
.said h3 { color: var(--c) !important; font-size: 18px; font-weight: 650; margin: 0 0 8px; }
.said p { color: #43555f; font-size: 15px; margin: 10px 0 0; }
.bar { display: grid; grid-template-columns: 74px 1fr 44px; gap: 12px; align-items: center; font-size: 15px; margin-top: 6px; }
.bar i { position: relative; height: 8px; background: #e3e9ed; border-radius: 2px; }
.bar i b { display: block; height: 100%; background: var(--c); border-radius: 2px; }
.bar u { position: absolute; top: -4px; width: 2px; height: 16px; background: #12232d; }
.bar span:last-child { text-align: right; font-variant-numeric: tabular-nums; }
"""
# Clinical and light: one blue for actions, colour otherwise only in the answer.
THEME = gr.themes.Base(primary_hue=gr.themes.colors.cyan, neutral_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_sm,
                       font=['Source Sans 3', 'Segoe UI', 'sans-serif']).set(
    body_background_fill='#eef2f5', button_primary_background_fill='#0b5a72',
    button_primary_background_fill_hover='#084558', button_primary_text_color='#ffffff')


# ── Gradio layout ─────────────────────────────────────────────────────────
def build(pipeline: CascadePipeline, classifier_name: str = '', segmenter_name: str = '') -> gr.Blocks:
    def analyze(image):
        if image is None:
            return None, empty_html('Choose an image first')
        img_rgb = to_rgb(image)
        r = pipeline.predict(img_rgb)
        return Image.fromarray(img_rgb if r['mask'] is None else overlay(img_rgb, r['mask'])), results_html(r, pipeline.limits)

    models = f'{classifier_name} and {segmenter_name}' if pipeline.trained else 'random weights'
    with gr.Blocks(title='FracDetect', analytics_enabled=False) as demo:
        gr.HTML(f"""
        <div id="header">
          <h1>FracDetect</h1>
          <p>Looks for a bone fracture in an X-ray and marks the place. Study project.</p>
          <p>Models: {escape(models)}</p>
        </div>""")
        gr.HTML(warning_html(pipeline, classifier_name))
        with gr.Row():
            with gr.Column():
                # image_mode=None: to_rgb() has to see the 16-bit original
                img_input = gr.Image(type='pil', image_mode=None, sources=['upload', 'clipboard'], label='X-ray', height=400)
                btn = gr.Button('Analyze', elem_id='analyze-btn', variant='primary')
                gr.Examples([str(ROOT / 'examples/drawn-broken.png'), str(ROOT / 'examples/drawn-whole.png')],
                            inputs=img_input, label='Drawn examples, not real X-rays')
            with gr.Column():
                img_output = gr.Image(type='pil', label='Result', height=400,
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
    a.add_argument('--classifier', type=Path, help='default: the second version, or the coursework one if only that is here')
    a.add_argument('--segmenter', type=Path, help='default: the newest one in notebooks/')
    args = a.parse_args()
    for path in (args.classifier, args.segmenter):
        if path and not path.exists():
            a.error(f'{path} not found')
    classifier = args.classifier or next((NOTEBOOKS / n for n in (SECOND_VERSION, COURSEWORK_CLASSIFIER) if (NOTEBOOKS / n).exists()), NOTEBOOKS / SECOND_VERSION)
    segmenter = args.segmenter or find_segmenter()
    if classifier.exists() and segmenter:
        demo = build(CascadePipeline(classifier, segmenter), classifier.name, segmenter.name)
    else:
        print('No trained models in notebooks/, starting a demo with random answers. To get them: python download.py')
        torch.manual_seed(0)
        demo = build(CascadePipeline())
    # Gradio follows the dark theme of the system, and this page is made for the light one.
    demo.launch(css=CSS, theme=THEME, js="() => document.body.classList.remove('dark')")


if __name__ == '__main__':
    main()
