<p>
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/header.webp">
  <img src="assets/header-motion.webp" alt="FracDetect AI: a bone in rows of blue light with an orange break in the middle, drawn with the project's own code" width="100%">
</picture>
</p>

Looks at a bone X-ray, says whether the bone is broken, names the part of the body and outlines the break. It is my university coursework in artificial intelligence, made in 2026 with PyTorch and a web page in Gradio.

The coursework reported 100% accuracy. That number turned out to say nothing. This page shows why, and what the models can really do.

> [!WARNING]
> Not a medical device. Do not use it to decide anything about a real injury.

| **281 of 281** | **0.84** | **0.49** |
|---|---|---|
| healthy test images that the coursework model calls broken | AUC of the same model trained again with healthy images, mean of four runs: 0.5 is guessing, 1 is perfect | Dice of the outline, mean over 61 broken bones: 0 is a miss, 1 is the same outline as drawn by hand |

AUC is how often a broken bone gets a higher probability than a healthy one. Dice is how much two outlines overlap. The numbers are from [results/coursework.txt](results/coursework.txt) and [results/with_healthy.txt](results/with_healthy.txt).

<img src="assets/screens/drawn-fracture.webp" alt="The app with a drawn bone on the left. On the right the same bone with the break marked in red, below it the answer: fracture 100%, bone: leg 92%. A yellow strip above says that this is not a medical device and that the first model calls every image broken" width="100%">

The app with the coursework models. The bone is a drawing made by [draw_examples.py](draw_examples.py), so no patient is shown. The outline is where the break was drawn. The 100% means nothing here: the unbroken bone gets it too.

<img src="assets/divider.webp" alt="" width="100%">

## How it works

```mermaid
flowchart LR
  A["X-ray"]:::warm --> B["Classifier<br/>ResNet50"]:::soft --> C["Segmenter<br/>U-Net, only above 50%"]:::soft --> D["Outline"]:::cool
  D ~~~ E[" "]:::gap ~~~ F[" "]:::gap ~~~ G[" "]:::gap ~~~ H[" "]:::gap
  classDef warm fill:#0C0F18,stroke:#FF4A1C,color:#F4F6FF
  classDef soft fill:#0C0F18,stroke:#FFB35C,color:#F4F6FF
  classDef cool fill:#0C0F18,stroke:#2F6BFF,color:#F4F6FF
  classDef gap fill:none,stroke:none
```

1. **Classifier.** A ResNet50 network looks at the image at 224 x 224 pixels and gives two answers at once: the probability of a fracture, and a probability for each of hand, leg, hip, shoulder and mixed. Learning two tasks with one network is called multi-task learning.
2. **Segmenter.** It runs only if the probability of a fracture is above 50%. A U-Net network looks at the image again at 512 x 512 pixels and decides for every pixel whether it belongs to the fracture.
3. **Outline.** The marked pixels are scaled back to the original image and shown in red.

<img src="assets/u-net.svg" alt="The segmenter. On the left the encoder makes the picture smaller in five steps, from 512 to 16 pixels, while the channels grow from 3 to 2048. On the right the decoder makes it larger again in five steps, from 32 to 512 pixels. Dashed lines copy the encoder steps to the decoder steps of the same size" width="100%">

## The perfect score came from a test without healthy bones

The models learn from [FracAtlas](https://doi.org/10.6084/m9.figshare.22363012.v6), an open set of 4,083 X-rays: 717 broken and 3,366 healthy. The coursework took the lists for training and testing from the folder `Fracture Split`. Those lists hold only the 717 broken ones. The model never saw a healthy bone, so it learned to say "broken" every time, and in a test without healthy bones that is always right.

I added healthy images to the test, then trained the classifier again the same way with healthy images in the training part too:

| Classifier | Found, of 61 | False alarms, of 281 | AUC |
|---|---|---|---|
| Says "broken" every time | 61 | 281 | 0.50 |
| Coursework | 61 | 281 | 0.43 |
| Trained again, seed 0 | 45 | 43 | 0.84 |
| Trained again, seed 1 | 41 | 43 | 0.85 |
| Trained again, seed 2 | 19 | 2 | 0.84 |
| Trained again, seed 0 once more | 37 | 41 | 0.82 |

A seed is the number that random choices start from. A graphics card adds small differences of its own, so even the same seed does not repeat exactly. The last four rows show how much luck there is in one training. The new classifier does tell broken from healthy, but not well: at the 50% limit it finds from 31 to 74% of the fractures. The run with the fewest false alarms also finds the fewest fractures. Its share of right answers looks good, 81 to 87%, but saying "healthy" every time gives 82%, because most images are healthy.

The network, the loss, the image changes during training and the five epochs are those of the coursework. Two things differ: the images, and that the epoch with the best AUC on the validation images is kept instead of the last one. The epochs of all four trainings are in [results/classifier_epochs.csv](results/classifier_epochs.csv), in the order of the table.

Three more corrections to the coursework:

- **Copies.** 22 of the 82 validation images are in the training list too, saved under other names. In some of them the lower part of the picture is damaged. So the validation scores in the notebook are probably too high. None of the 61 test images has such a copy. In my new split, [splits/](splits), no image is in two parts at once. [make_splits.py](make_splits.py) finds copies by comparing whole images and their upper halves. FracAtlas does not say which images show the same person, so that kind of leak cannot be ruled out. Source: [results/splits.txt](results/splits.txt).
- **Outline.** The report gives Dice 0.4851 for the fifth and last version of the segmenter. The output saved in the notebook shows that the fourth one was tested, and it gives the same number again. The fifth, which the app uses, gets 0.5026. Both numbers are means over batches of four images, as in the coursework. The plain mean over the 61 images is 0.49. In 10 of them it misses the fracture completely.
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

Open http://127.0.0.1:7860, click one of the two drawn bones and press Analyze. `download.py` gets the two coursework models, 225 MB, from [my Google Drive](https://drive.google.com/drive/folders/12xBrGNI7BdlwKPXDO2MbMS25_TzWwuTd), no account needed. Without them the app starts as a demo with random answers and says so. No graphics card is needed. If the port is taken, set another one: `GRADIO_SERVER_PORT=7861 python app.py`.

## Repeat the measurements

```bash
python download.py --data
python make_splits.py
python evaluate.py
python train_classifier.py
python evaluate.py --classifier notebooks/classifier_with_healthy.pth
python app.py --classifier notebooks/classifier_with_healthy.pth
```

`--data` adds FracAtlas, 338 MB. Each of the four trainings took 16 to 29 minutes on a laptop with an RTX 3050, the seconds of every epoch are in [results/classifier_epochs.csv](results/classifier_epochs.csv). On Windows `pip` installs PyTorch for the processor only. For an NVIDIA card run this before the line with `requirements.txt`:

```bash
pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

The segmenter is trained only in [the coursework notebook](notebooks/exploration_main.ipynb), 200 epochs in four runs. The notebook also needs `pip install notebook matplotlib scikit-learn tqdm`.

## Tests

```bash
python -m pytest
```

The tests need neither the models nor FracAtlas. They check that the segmenter runs only above the threshold, compare image preparation, masks, data loading and the loss with the notebook's own cells, train for three epochs on invented images to see that the best one is kept, look for copies, whole and damaged, and ask the running app about both drawings. GitHub Actions runs them on every pull request.

What was checked and how:

- With the real models and the real dataset: the commands under "Run it" and "Repeat the measurements", and the numbers in [results/](results).
- With random weights and invented images: the tests.
- Not checked: X-rays from anywhere but FracAtlas, and the training of the segmenter. I did not run the notebooks again from start to end.

## What it does not do yet

- Find fractures reliably. At a threshold of 50% the classifier trained with healthy images misses from 26 to 69% of them. The next steps are a threshold chosen on the validation images, and training for longer than five epochs.
- Publish that classifier. `download.py` brings the coursework one, the better one has to be trained.
- Outline well. The segmenter learned from 574 images, and half of the overlap is still missing.
- Read DICOM, the format hospitals use. PNG, JPEG and WebP work, 16-bit PNG too.

## The coursework

The technical report is in Ukrainian and stays as it was written, with the 100% in it: [reports/project_report.md](reports/project_report.md).

FracAtlas is by Iftekharul Abedeen and co-authors, [Scientific Data, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10404222/), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). A few of its images are in the saved outputs of the notebooks, with fractures marked on top.
