<p>
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/header.webp">
  <img src="assets/header-motion.webp" alt="FracDetect AI: a bone in rows of blue light with an orange break in the middle, drawn with the project's own code" width="100%">
</picture>
</p>

**[Open the demo](https://latkoartem.github.io/multitask-bone-fracture-ai/)**: two models read the same X-ray in your browser, in English or Ukrainian. Your own picture stays on your computer.

FracDetect looks at a bone X-ray and says whether the bone is broken, or that it is not sure. It began in 2026 as my university coursework in artificial intelligence. The coursework reported 100% accuracy, and that number said nothing: the model calls every bone broken. This page shows how that happened, how I found it, and what the second version can do.

> [!WARNING]
> Not a medical device. Do not use it to decide anything about a real injury.

| | Coursework model | Second version |
|---|---|---|
| Healthy bones called broken, of 281 | **281** | **10** |
| Fractures called healthy, of 61 | **0** | **6** |
| Answers "not sure", of 342 | cannot say it | **105** |
| AUC | **0.43** | **0.91** |

The second version is still a weak reader. It called 6 of 61 fractures healthy, and on 105 of 342 images, almost a third, it could not decide.

AUC is how often a broken bone gets a higher probability than a healthy one: 0.5 is guessing, 1 is perfect. All numbers are from the same 342 test images, [results/test.txt](results/test.txt).

<img src="assets/screens/healthy-hand.webp" alt="The demo. In the middle an X-ray of a healthy hand. On the right the answers of two models: the coursework model says fracture, 100%, and is marked as wrong, the second version says that no fracture is seen, 3%, and is marked as right" width="100%">

A healthy hand from the test images in the demo. The coursework model is sure that it is broken. The numbers were computed in the browser.

<img src="assets/divider.webp" alt="" width="100%">

## How it works

```mermaid
flowchart LR
  A["X-ray"]:::warm --> B["4 networks,<br/>averaged"]:::soft --> C["Two limits"]:::soft --> D["Healthy, broken<br/>or not sure"]:::cool
  D --> E["Marked place<br/>U-Net"]:::soft
  E ~~~ F[" "]:::gap
  classDef warm fill:#0C0F18,stroke:#FF4A1C,color:#F4F6FF
  classDef soft fill:#0C0F18,stroke:#FFB35C,color:#F4F6FF
  classDef cool fill:#0C0F18,stroke:#2F6BFF,color:#F4F6FF
  classDef gap fill:none,stroke:none
```

1. **Four small networks**, EfficientNet-B2, look at the picture at 384 x 384 pixels, and their answers are averaged. They differ only in the random numbers they started from. Each one also learned to point at the outlines drawn by radiologists.
2. **Two limits** turn the probability into an answer. Below 5.6% it is "no fracture seen", from 46.6% it is "fracture", and between them "not sure, a doctor has to look".
3. **The marked place** comes from the coursework: a U-Net that decides for every pixel of a 512 x 512 picture whether it belongs to the fracture. It does not run when the answer is "no fracture seen".

In the demo all of this runs in the browser with onnxruntime-web. The models are files of the page, there is no server that answers.

<img src="assets/u-net.svg" alt="The segmenter. On the left the encoder makes the picture smaller in five steps, from 512 to 16 pixels, while the channels grow from 3 to 2048. On the right the decoder makes it larger again in five steps, from 32 to 512 pixels. Dashed lines copy the encoder steps to the decoder steps of the same size" width="100%">

## The perfect score came from a test without healthy bones

The models learn from [FracAtlas](https://doi.org/10.6084/m9.figshare.22363012.v6), an open set of 4,083 X-rays: 717 broken and 3,366 healthy. The coursework took the lists for training and testing from the folder `Fracture Split`. Those lists hold only the 717 broken ones. The model never saw a healthy bone, so it learned to say "broken" every time, and in a test without healthy bones that is always right.

I added 281 healthy images to the same test. The coursework model called all of them broken, and the lowest probability it gave to a healthy bone is 0.9977. Source: [results/coursework.txt](results/coursework.txt).

## My first repair had a leak

First I trained the coursework network again with healthy images. Four runs gave an AUC from 0.82 to 0.85, kept in [results/with_healthy.txt](results/with_healthy.txt). Those numbers may be too high too.

FracAtlas does not say which images show the same person, but its numbers give it away. The arm in image 1831 wears the same bracelet as the arm in image 1833. In my first split 285 of the 342 test images had such a neighbour in the training part: the same part of the body, a number no more than 3 away. A model can learn to know the person instead of the fracture.

Now [make_splits.py](make_splits.py) keeps such neighbours in one part. The test list did not change. 1,182 images left the training part and 88 the validation part, so there is less to learn from. Source: [results/splits.txt](results/splits.txt).

The repair is not complete. Two images count as neighbours there only when all their labels of the body are the same. Image 2236, "shoulder", is in the test, and 2237, "hand, shoulder, several parts", stayed in the training part. 52 of the 342 test images still have a close number there with a common part of the body. They did not make the result look better: without them the AUC of the second version is 0.930 instead of 0.905. Source: [results/near.txt](results/near.txt).

## Everything was chosen before the test

I compared five trainings on the 370 validation images, 77 of them broken:

| Network | AUC on the validation images |
|---|---|
| EfficientNet-B2, learns from the outlines too | 0.927 |
| EfficientNet-B2 | 0.913 |
| EfficientNet-B0, outlines too | 0.912 |
| ResNet50, outlines too | 0.883 |
| ConvNeXt Nano, outlines too | 0.858 |

Source: [results/ensemble_compare.csv](results/ensemble_compare.csv). Each row is one training, so small differences may be luck. The best one was trained three more times with other random numbers. The average of the four has an AUC of 0.941 on the same images.

The limits were set there as well. The lower one keeps at least 95% of the broken bones from being called healthy, the upper one keeps at least 97% of the healthy ones from being called broken: [results/validation.txt](results/validation.txt). Then the test ran once.

## The result on 342 test images

| | Coursework model | Second version |
|---|---|---|
| Broken bones not called healthy | 100% (100% to 100%) | 90% (82% to 97%) |
| Broken bones called broken | 100% (100% to 100%) | 59% (46% to 71%) |
| Healthy bones called healthy | 0% (0% to 0%) | 66% (60% to 71%) |
| Healthy bones called broken | 100% (100% to 100%) | 4% (1% to 6%) |
| Answers "not sure" | 0% (0% to 0%) | 31% (26% to 36%) |
| Right answers when it is sure | 18% (14% to 22%) | 93% (90% to 96%) |
| AUC | 0.43 (0.36 to 0.50) | 0.91 (0.86 to 0.94) |
| Gap between promised and real probability | 0.82 (0.78 to 0.86) | 0.03 (0.02 to 0.07) |

In brackets is the 95% interval: how much the number could change with other images of the same kind. Source: [results/test.txt](results/test.txt).

Where the second version does decide, it is right in 93 cases out of 100, but saying "healthy" every time would already be right in 82, because most of the images are healthy.

Part of its success may not be about bones at all. In 21 of the 61 fractures the arm or leg is already in a cast or a splint, or held by metal. The model missed none of those. Of the other 40 it found 19, was not sure about 15 and missed 6, and its AUC falls from 0.91 to 0.87. The casts were counted by eye, not by a doctor: [results/treated.csv](results/treated.csv), [results/treated.txt](results/treated.txt).

Three more corrections to the coursework:

- **Copies.** 22 of the 82 validation images were in the training list too, saved under other names. In some of them the lower part of the picture is damaged. So the validation scores in the notebook are probably too high. None of the 61 test images has such a copy.
- **Marked place.** The report gives Dice 0.4851 for the fifth and last version of the segmenter. Dice is how much two outlines overlap, from 0 to 1. The output saved in the notebook shows that the fourth one was tested, and it gives the same number again. The fifth, which the app uses, gets 0.5026. Both are means over batches of four images, as in the coursework. The plain mean over the 61 images is 0.49. In 10 of them it misses the fracture completely.
- **Part of the body.** The F1 score of 0.9055 in the report was measured on the training images. On the test images it is 0.887. F1 is 1 when nothing is missed and nothing is named by mistake.

## Run it

You need Python 3.12.

```bash
git clone https://github.com/LatkoArtem/multitask-bone-fracture-ai
cd multitask-bone-fracture-ai
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python download.py
python app.py
```

Open http://127.0.0.1:7860, click one of the two drawn bones and press Analyze. `download.py` gets the second version, 63 MB, from the [release](https://github.com/LatkoArtem/multitask-bone-fracture-ai/releases/tag/models-v2) and the two coursework models, 225 MB, from [my Google Drive](https://drive.google.com/drive/folders/12xBrGNI7BdlwKPXDO2MbMS25_TzWwuTd), no account needed. Without them the app starts with random answers and says so. No graphics card is needed. If the port is taken, set another one: `GRADIO_SERVER_PORT=7861 python app.py`. The coursework classifier runs with `python app.py --classifier notebooks/multitask_classifier.pth`.

The page of the demo needs Node.js 22 and the three model files, which the first line makes from the downloaded ones:

```bash
python export_onnx.py
cd web
npm ci
npm run dev
```

## Repeat the measurements

```bash
python download.py --data
python make_splits.py
python evaluate.py
python evaluate_ensemble.py test
python evaluate_ensemble.py treated
python evaluate_ensemble.py near
python export_onnx.py
python export_onnx.py --check
```

`--data` adds FracAtlas, 338 MB. `evaluate.py` measures the coursework models, `evaluate_ensemble.py test` compares both classifiers, `treated` counts the fractures in a cast, `near` leaves out the neighbours that are still in the training part. The last one runs the files for the browser, whose weights are stored in 8 bits, on the same images. The AUC stays the same, 7 of 342 answers close to a limit change: [results/onnx.txt](results/onnx.txt).

To train the second version again:

```bash
python train_ensemble.py --prepare
python train_ensemble.py --seed 0 --out notebooks/reader-0.pth
python train_ensemble.py --seed 1 --out notebooks/reader-1.pth
python train_ensemble.py --seed 2 --out notebooks/reader-2.pth
python train_ensemble.py --seed 3 --out notebooks/reader-3.pth
python evaluate_ensemble.py choose notebooks/reader-0.pth notebooks/reader-1.pth notebooks/reader-2.pth notebooks/reader-3.pth
```

One training took 10 to 13 minutes on a laptop with an RTX 3050 and 4 GB of video memory. An interrupted one continues with the same command. On Windows `pip` installs PyTorch for the processor only. For an NVIDIA card run this before the line with `requirements.txt`:

```bash
pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

The first repair is [train_classifier.py](train_classifier.py), its epochs are in [results/classifier_epochs.csv](results/classifier_epochs.csv). The segmenter is trained only in [the coursework notebook](notebooks/exploration_main.ipynb), 200 epochs in four runs. The notebook also needs `pip install notebook matplotlib scikit-learn tqdm`.

## Tests

```bash
python -m pytest
cd web && npm run build && npm test
```

The tests need neither the models nor FracAtlas. `npm test` opens the built page in an installed Chrome. Among other things the tests check that the limits keep their promises, that "not sure" is the same in Python and in the browser code, that the exported files answer like PyTorch, that an interrupted training ends with the same weights, that no image with the same labels of the body and a close number is in another part of the split, that the page shows the numbers of the test run, and that on a phone the chosen X-ray comes into view. GitHub Actions runs them on every pull request.

What was checked and how:

- With the real models and the real dataset: the commands under "Run it" and "Repeat the measurements", the numbers in [results/](results), and the demo in Chrome.
- With random weights and invented images: the tests.
- Not checked: X-rays from anywhere but FracAtlas, and the training of the segmenter. I did not run the notebooks again from start to end.

## What it does not do yet

- Find fractures reliably. It misses one in ten and hands a third of the images back to a doctor. More images of fresh fractures, without a cast, would help most.
- Prove itself elsewhere. All images come from FracAtlas, X-rays from other hospitals were not tried.
- Mark the place well. That network learned from 574 images in the coursework, and half of the overlap with the radiologists' outline is still missing.
- Load fast on a slow connection. The demo downloads about 53 MB for both classifiers and 5 MB more for the marked place.
- Read hospital files. DICOM does not open. PNG, JPEG and WebP work, 16-bit PNG too.

## The coursework

The technical report is in Ukrainian and stays as it was written, with the 100% in it and a note above it: [reports/project_report.md](reports/project_report.md).

FracAtlas is by Iftekharul Abedeen and co-authors, [Scientific Data, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10404222/), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The demo shows some of its test images unchanged, and a few more are in the saved outputs of the notebooks, with fractures marked on top. The four networks started from EfficientNet weights published in [timm](https://github.com/huggingface/pytorch-image-models) under Apache 2.0.
