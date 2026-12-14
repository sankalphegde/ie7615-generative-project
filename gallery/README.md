# Gallery

Images generated with Stable Diffusion v1.5 and CLIP ViT-L/14 conditioning. Unless noted, settings are DPM-Solver++,
25 steps, guidance w = 7.5. Numbers on the images are CLIPScores (CLIP ViT-B/32, 100 x cosine).

| File | What it shows |
|---|---|
| `01_final_settings.jpg` | The ten Milestone 2 prompts with the final settings, seed 42. Failures kept in: (b) has no bananas, (c) has the frisbee in front of the mouth, (d) has no rain. |
| `02_single_object.jpg` | Single-object prompts, four seeds each. 12 of 12 correct. |
| `03_counting.jpg` | Counting prompts. 8 of 12 correct. |
| `04_spatial_relation.jpg` | Spatial prompts. 3 of 12 correct; "a red ball to the left of a blue box" failed for every seed. |
| `05_attribute_binding.jpg` | Two objects with two colors. 4 of 12 correct; colors move between objects. |
| `06_composition.jpg` | Unusual compositions. Every "horse riding an astronaut" sample shows an astronaut riding a horse, yet these get the highest CLIPScores. |
| `07_guidance_scale.jpg` | Four COCO captions at w = 1, 3, 5, 7.5, 10, 15 with a fixed seed per row. |
| `08_real_vs_25_vs_10_steps.jpg` | Real COCO photo, configuration A (25 steps) and configuration B (10 steps) for the same caption and seed. |
| `09_best_worst_clipscore.jpg` | COCO captions with the highest and lowest CLIPScore in configuration A, next to the real photos. |

Prompts for `01_final_settings.jpg`:
(a) A man carrying a bag walking down the train tracks;
(b) A row of beer bottles and bananas on a wooden counter;
(c) A large brown dog holding a neon frisbee in his mouth;
(d) A red vintage bicycle leaning against a brick wall in the rain;
(e) A watercolor painting of a lighthouse at sunset;
(f) A plate of pasta with tomato sauce and basil on a table;
(g) Two children flying a kite on a beach;
(h) A black cat sleeping on a laptop keyboard;
(i) A city bus stopped at a traffic light on a rainy street;
(j) A snowy mountain village at night with warm lights in the windows.
