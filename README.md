# From Words to Worlds: Text-to-Image Generation

**IE 7615 Deep Learning for AI, Generative Project.** Study Group 6: Sankalp Hegde, Reshma Jose, Jairaghavendra Sridhar

A text-to-image pipeline that conditions a pretrained latent diffusion model (Stable Diffusion v1.5) on CLIP text
embeddings, tuned and evaluated on COCO 2017 image-caption pairs.

**Final report:** [`report/final_report.pdf`](report/final_report.pdf) (LaTeX source and figures in [`report/final/`](report/final/))
**Slides:** [`presentation/final_presentation_group6.pdf`](presentation/final_presentation_group6.pdf)
**Gallery:** [`gallery/`](gallery/)
**Live demo:** [`Live_Demo_Gradio.ipynb`](Live_Demo_Gradio.ipynb)

## Main results

| Setting (2,048 generated vs. 4,926 real images) | FID | KID x1000 | IS | CLIPScore | s / image (T4) |
|---|---|---|---|---|---|
| Real vs. real (two halves of the real set) | 25.89 | -0.05 | 28.49 | 31.34 | - |
| A: DPM-Solver++, 25 steps, w = 7.5 | 32.94 | 4.71 | 27.58 | 32.19 | 3.35 |
| B: DPM-Solver++, 10 steps, w = 7.5 | 33.58 | 5.05 | 27.00 | 32.09 | 1.52 |

- 10 steps is nearly as good as 25 on every metric and 2.2x faster.
- Guidance trades realism for alignment: KID is lowest at w = 3, CLIPScore gains only 0.23 between w = 7.5 and 15.
- On 15 prompts x 4 seeds, single objects were correct 12/12, counting 8/12, composition 5/12, attribute binding 4/12,
  spatial relations 3/12.
- CLIPScore does not catch these failures. Composition prompts had the highest mean CLIPScore (35.23) even though
  every "horse riding an astronaut" image shows an astronaut riding a horse.

## Milestones

| Milestone | Focus | Files |
|---|---|---|
| 1 | Dataset, environment, CLIP embedding baseline, first samples | [`report/milestone1_proposal.pdf`](report/milestone1_proposal.pdf), [`notebooks/01_text_embedding_baseline.ipynb`](notebooks/01_text_embedding_baseline.ipynb), [`src/`](src/) |
| 2 | Text encoder integration; guidance, sampler, step and seed tuning | [`Milestone2.ipynb`](Milestone2.ipynb), [`generate.py`](generate.py), [`outputs/`](outputs/) |
| 3 | FID, KID, IS, CLIPScore at 2,048 images; sample-size study; guidance sweep; qualitative alignment | [`Milestone3_Evaluation.ipynb`](Milestone3_Evaluation.ipynb), [`report/milestone3_report.pdf`](report/milestone3_report.pdf) |
| 4 | Final report with ethical reflection, gallery, slides, live demo | [`report/final_report.pdf`](report/final_report.pdf), [`gallery/`](gallery/), [`presentation/`](presentation/), [`Live_Demo_Gradio.ipynb`](Live_Demo_Gradio.ipynb) |

### Milestone 1: dataset and baseline

| Task | Result |
|---|---|
| Dataset | COCO 2017 val: 5,000 images, 25,014 captions, cleaned to **4,958 images, 24,788 captions** ([`stats.json`](data/processed/stats.json)) |
| Preprocessing | Caption normalisation, de-duplication, 5 to 40 word filter (all within CLIP's 77 tokens); RGB conversion, short side at least 256 px, centre crop to 512 x 512 |
| Text embedding baseline | CLIP ViT-B/32: matched cosine 0.305 vs. 0.154 random; caption-to-image R@1 51.5% (1k pairs), 29.5% (4,958 pairs) |
| First samples | [`outputs/m1_samples/`](outputs/m1_samples/): five prompts, DPM-Solver, 25 steps, w = 7.5, seed 42, with CLIP scores |

### Milestone 2: text-conditioned generation and tuning

- Integrated CLIP ViT-L/14 with SD v1.5 by passing our own `prompt_embeds` (1 x 77 x 768); identical to the built-in
  pipeline (mean pixel difference 0.0).
- BERT-base control: same 768 width, but the output is noise, since the U-Net was trained on CLIP's embedding space.
- Guidance sweep w in {1, 3, 5, 7.5, 10, 15}; samplers {DPM-Solver++, DDIM, Euler} x {10, 25, 50} steps; Karras
  sigmas; top four settings repeated with seeds 0, 42, 1234. 263 generations in
  [`outputs/milestone2_log.csv`](outputs/milestone2_log.csv).

| Setting (mean over 3 seeds) | Mean CLIP | Seed std | s / image |
|---|---|---|---|
| Euler, 25 steps, w = 7.5 | 32.71 | 0.33 | 4.5 |
| DPM-Solver++, 10 steps, w = 7.5 | 32.70 | 0.77 | 1.9 |
| DPM-Solver++, 25 steps, w = 7.5 (final) | 32.66 | 0.39 | 4.3 |
| DPM-Solver++, 25 steps, w = 10 | 32.62 | 1.11 | 4.5 |

Differences between the top settings were smaller than seed variation, so we kept DPM-Solver++, 25 steps, w = 7.5.

### Milestone 3: evaluation

Two configurations (25 and 10 steps) on 2,048 COCO captions each, paired on caption and seed (seed 42 + i). FID on
subsets of 250 to 2,048 images shows the absolute FID has not converged but the ranking is stable from 1,000 images
onward. Guidance sweep on 300 images per setting. 15 prompts in five failure categories, four seeds each. Details in
[`report/milestone3_report.pdf`](report/milestone3_report.pdf).

### Milestone 4: final report, gallery and demo

- [`report/final_report.pdf`](report/final_report.pdf): 7-page IEEE-format report covering all milestones, plus
  limitations and an ethical reflection (training data and consent, bias, misuse, evaluation honesty, energy).
- [`gallery/`](gallery/): final-setting images, all five qualitative categories, guidance grid, and real vs. 25 vs. 10
  steps. See [`gallery/README.md`](gallery/README.md) for prompts.
- [`Live_Demo_Gradio.ipynb`](Live_Demo_Gradio.ipynb): Gradio app for Colab with four tabs (Create, Compare strength,
  Fast vs quality, About). Runtime > Change runtime type > T4 GPU, then Run all, and open the `gradio.live` link from
  the last cell. Startup takes about 5 minutes; a 25-step image takes about 3.5 s. The safety checker is on in the
  demo because the link is public.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# COCO 2017 val images + captions (~1.1 GB)
mkdir -p data/raw && cd data/raw
curl -O http://images.cocodataset.org/zips/val2017.zip && unzip -q val2017.zip
curl -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip && unzip -q annotations_trainval2017.zip
cd ../..
```

Model weights (Stable Diffusion v1.5 and CLIP) download from Hugging Face on first use. Milestones 2 and 3 and the
demo were run on a Colab T4; the Milestone 1 scripts also run on Apple MPS (about 29 s per image).

## Run

```bash
python src/prepare_dataset.py            # -> data/processed/pairs.csv, images/ (512 x 512), stats.json
python src/build_notebook.py             # writes notebooks/01_text_embedding_baseline.ipynb
python src/sample_runs.py                # -> outputs/m1_samples/ (5 images, grid, CLIP scores)
```

`Milestone2.ipynb` and `Milestone3_Evaluation.ipynb` are meant to be run top to bottom on Colab.

## Repository structure

```
├── Milestone2.ipynb               # generation and tuning
├── Milestone3_Evaluation.ipynb    # FID / KID / IS / CLIPScore, guidance sweep, qualitative alignment
├── Live_Demo_Gradio.ipynb         # interactive demo
├── generate.py                    # pipeline, prompt encoding, CLIP scoring, batch logging
├── src/                           # Milestone 1 dataset cleaning, baseline notebook builder, sample runs
├── notebooks/                     # Milestone 1 text embedding baseline
├── data/processed/                # pairs.csv, stats.json, embedding_baseline.json (no COCO images committed)
├── outputs/                       # Milestone 1 and 2 generated images and logs
├── gallery/                       # curated generated images
├── presentation/                  # final slides
└── report/                        # milestone reports and the final report (PDF + LaTeX)
```

## Data and license notes

COCO 2017 images are under Flickr terms and the annotations under CC BY 4.0. The COCO dataset is not redistributed
here; a few real photos appear only in comparison figures (gallery 08 and 09, and the reports). Stable Diffusion v1.5 weights are under the CreativeML OpenRAIL-M license.
