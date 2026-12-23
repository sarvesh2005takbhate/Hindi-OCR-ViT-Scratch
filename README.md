# Hindi Handwriting-style OCR with a Vision Transformer from Scratch

A small image-to-text model that reads synthetic images of Hindi words. A ViT encoder looks at the image and a Transformer decoder writes the word one Unicode character at a time. Everything is plain PyTorch: all attention is hand-written, with no `nn.MultiheadAttention`, no `nn.Transformer`, no HuggingFace and no pretrained weights.

The main experiment compares two ways of cutting the image into patches:

| Config | Patch (height × width) | Tokens per image |
|---|---|---|
| A: square | 4 × 4 | 256 |
| B: column | 32 × 4 (full height) | 32 |

![Rendered samples](images/sample_grid.png)

## Results

40,000 training images, 15 epochs per config, RTX 3050 Laptop GPU (4 GB). CER is total character edits divided by total reference characters. No test word appears in training.

| Config | Parameters | Train time / epoch | Seen fonts CER | Seen fonts word acc | Unseen fonts CER | Unseen fonts word acc |
|---|---|---|---|---|---|---|
| A: square 4×4 | 3,636,542 | 64.5 s | 63.19% | 3.65% | 69.09% | 2.35% |
| **B: column 32×4** | 3,615,038 | 9.1 s | **8.97%** | **71.60%** | **42.53%** | **38.70%** |

The two unseen fonts behave very differently, so the average hides the real picture:

| Unseen font | A: CER | A: word acc | B: CER | B: word acc |
|---|---|---|---|---|
| Mukta (regular sans-serif) | 59.70% | 3.90% | 7.57% | 74.55% |
| Kalam (handwriting-style) | 78.51% | 0.80% | 77.56% | 2.85% |

![Training curves](images/training_curves.png)

## Findings

- **Column patches win clearly under this training budget.** Config B is far more accurate and about 7× faster per epoch.
- **Config A had not learned the task well after 15 epochs.** This shows that square patches learn more slowly here. It does not show that they would stay worse with longer training or their own tuning.
- **B generalises to a similar unseen font, but not to handwriting style.** Mukta scores about the same as the seen fonts. Kalam mostly fails. No handwriting-style font was in the training set.
- **Among the seen fonts, Rozha One is hardest for B** (15.48% CER, against 5.72% for Noto Sans Devanagari).
- **Position embedding scale mattered a lot.** In a first trial of B, the usual init (std 0.02) was about 7× smaller than the patch features, and validation CER stopped at 52.7%. Two changes, std 0.2 and a gentler thin-stroke augmentation, brought it to 8.2%. In a separate 8-epoch comparison that changed only the init, CER fell from 87.3% to 39.8%.

### Error analysis

Share of character edits in each category:

| Config | Test split | Conjunct | Matra | Similar letter | Other |
|---|---|---|---|---|---|
| A | seen fonts | 33% | 22% | 6% | 39% |
| A | unseen fonts | 32% | 26% | 4% | 38% |
| B | seen fonts | 52% | 30% | 10% | 8% |
| B | unseen fonts | 35% | 27% | 3% | 35% |

For B on seen fonts, the most common edits are a dropped halant (305), a dropped anusvara (119), a dropped र (106), and mix-ups between ू, ु and ृ. Other frequent swaps are ध→घ and ब→व. These are small marks or near-identical shapes. "Conjunct" includes any edit to a consonant next to a halant, and "similar letter" uses a hand-written list, so the categories are approximate.

![Example failures](images/failures.png)

### Does attention move left to right?

Yes for config B. Over 1,000 seen-font test words, the correlation between character index and attended image position averages **0.972**, and 92.1% of steps move right. For config A the correlation is 0.869, with 82.2% of steps moving right.

The matra ि is the interesting exception: it is stored after its consonant but drawn before it. In B, attention moves only 1.3 px on average when writing ि, against 8.4 px for a typical step.

![Cross-attention, config B](images/cross_attention_B.png)

Each row is one predicted character. Darker blue means more attention (last decoder layer, mean over heads). With square patches the model can also attend vertically, for example to the top of the image for ै and the bottom for ू: see [the config A figure](images/cross_attention_A.png).

## Architecture

```
image 1×32×128 → patches → ViT encoder (4 pre-norm layers) → patch tokens
                                                                 ↓ cross-attention
<sos> क म ...  → embedding + sinusoidal positions → decoder (3 layers) → next character
```

- **Encoder** (from [VIT_Scratch](https://github.com/sarvesh2005takbhate/VIT_Scratch)): width 192, 4 heads, MLP 768, learnable 1D positions, no CLS token.
- **Decoder** (from [Arithmetic-Transformer](https://github.com/sarvesh2005takbhate/Arithmetic-Transformer-Neural-Arithmetic-Reasoning)): width 192, 4 heads, causal mask, cross-attention to all patch tokens, greedy decoding.
- **Training**: AdamW (3e-4, weight decay 0.05), 1 warmup epoch then cosine decay, label smoothing 0.1, gradient clipping 1.0, batch 128, mixed precision. The weights with the best validation CER are kept.

## Data

- **Words**: random 2–4 syllable words plus 320 common Hindi words. Most words are therefore not real Hindi.
- **Fonts**: six for training (Noto Sans Devanagari, Noto Serif Devanagari, Hind, Poppins, Yatra One, Rozha One) and two held out (Mukta, Kalam), all from Google Fonts.
- **Augmentation**: rotation ±3°, scaling, stroke thickness, blur and noise.
- **Splits**: 40,000 train, 4,000 validation, 4,000 test with seen fonts, 4,000 test with unseen fonts.

Devanagari needs proper text shaping, so Pillow must have `raqm` support. The notebook checks this and stops if it is missing.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook ocr_vit.ipynb
```

The notebook downloads the fonts, generates the data, trains both models and saves all figures. The full run took about 21 minutes.

## Limitations

- All images are synthetic. The model has not been tested on real handwriting or scans.
- Each config was trained once with one seed.
- The position init was chosen using config B only.

## Multi-script extension

[`multiscript_ocr.ipynb`](multiscript_ocr.ipynb) extends the project to five scripts: Devanagari, Bengali, Telugu, Tamil and Gujarati. It uses the column-patch model (config B) with the same training recipe, and compares:

- **Per-script**: five separate models, each trained on 30,000 images of one script.
- **Unified**: one model trained on all 150,000 images. It is not told which script an image is in.

All models have 3,668,938 parameters and share one 202-token vocabulary. Words are random syllables only, moved between scripts using the parallel layout of the Unicode blocks. Noto Sans and Noto Serif are used for training, and the matching Hind-family font is held out. Each test set has 2,000 images, and no test word appears in training.

![Samples per script](images/ms_sample_grid.png)

### Unified vs per-script

One epoch of the unified model has 5× more images, so with equal epochs it also gets 5× more updates. The per-script models were therefore trained twice: for the same number of **epochs** as the unified model (15 epochs, 3,510 updates) and for the same number of **updates** (75 epochs, 17,550 updates; the unified model gets 17,565). Everything else is the same.

| Script | Model | Seen CER | Seen word acc | Unseen CER | Unseen word acc |
|---|---|---|---|---|---|
| Devanagari | per-script, 15 epochs | 8.12% | 73.90% | 32.99% | 22.85% |
| Devanagari | per-script, 75 epochs | **0.87%** | **97.40%** | 13.21% | 56.75% |
| Devanagari | unified, 15 epochs | 1.68% | 94.80% | **10.59%** | **63.40%** |
| Bengali | per-script, 15 epochs | 8.96% | 72.55% | 46.88% | 10.25% |
| Bengali | per-script, 75 epochs | **1.09%** | **96.45%** | **28.41%** | **29.10%** |
| Bengali | unified, 15 epochs | 2.89% | 90.50% | 32.10% | 26.05% |
| Telugu | per-script, 15 epochs | 10.80% | 61.45% | 37.78% | 18.30% |
| Telugu | per-script, 75 epochs | **0.55%** | **97.20%** | **20.16%** | **42.70%** |
| Telugu | unified, 15 epochs | 2.05% | 89.85% | 25.12% | 34.10% |
| Tamil | per-script, 15 epochs | 9.61% | 73.30% | 26.07% | 32.85% |
| Tamil | per-script, 75 epochs | **0.23%** | **99.15%** | **11.04%** | **59.10%** |
| Tamil | unified, 15 epochs | 1.82% | 94.85% | 15.26% | 47.70% |
| Gujarati | per-script, 15 epochs | 6.97% | 75.20% | 25.50% | 30.20% |
| Gujarati | per-script, 75 epochs | **0.78%** | **97.50%** | 13.56% | 50.65% |
| Gujarati | unified, 15 epochs | 1.82% | 94.65% | **13.23%** | **50.95%** |
| Average | per-script, 15 epochs | 8.89% | 71.28% | 33.84% | 22.89% |
| Average | per-script, 75 epochs | **0.70%** | **97.54%** | **17.28%** | **47.66%** |
| Average | unified, 15 epochs | 2.05% | 92.93% | 19.26% | 44.44% |

![CER at equal epochs and equal updates](images/ms_equal_updates.png)

Training took 11.0 minutes for all five per-script models at 15 epochs, 48.0 minutes at 75 epochs, and 10.5 minutes for the unified model.

### Low-data experiment: 3,000 Telugu images

Tested on Telugu. The unified model still sees the full 30,000 images of the other four scripts.

| Model | Updates | Seen CER | Seen word acc | Unseen CER | Unseen word acc |
|---|---|---|---|---|---|
| Per-script, 15 epochs | 345 | 92.30% | 0.00% | 94.15% | 0.00% |
| Per-script, 150 epochs | 3,450 | 51.57% | 9.80% | 71.23% | 1.80% |
| Per-script, 626 epochs (equal updates) | 14,398 | 32.94% | 26.40% | 56.78% | 6.40% |
| **Unified, 15 epochs** | 14,400 | **24.56%** | **33.70%** | **50.90%** | **9.75%** |

### Findings

- **With full data, the unified model's advantage came from more training.** At equal epochs it is better on every script. At equal updates the per-script models are better on seen fonts for all five scripts (average CER 0.70% vs 2.05%).
- **On unseen fonts the equal-updates result is mixed.** Per-script is better on Bengali, Telugu and Tamil, unified is better on Devanagari, and Gujarati is nearly tied (13.56% vs 13.23% CER). The average slightly favours per-script (17.28% vs 19.26%).
- **The unified model is cheaper to train.** It needs one model and 10.5 minutes, against five models and 48.0 minutes for the 75-epoch per-script set. For about the same total training time (five per-script models at 15 epochs, 11.0 minutes), the unified model is much better.
- **With only 3,000 Telugu images, the unified model still wins at equal updates**: 24.56% vs 32.94% CER on seen fonts and 50.90% vs 56.78% on the unseen font. More training explains part of the earlier gap, but not all of it. Both are far from the results with 30,000 Telugu images.
- **Unseen fonts remain much harder** for every model. Bengali is the hardest (28.41% CER at best).
- **The unified model rarely mixes up scripts.** On seen fonts, 6 of about 60,000 predicted characters were from the wrong script. On unseen fonts it was at most 0.54% of characters, except for Bengali: 7.98% of characters and 9.70% of words, almost all read as Devanagari.

### Cross-attention, one example per script

![Cross-attention per script](images/ms_cross_attention.png)

Unified model, last decoder layer. In these five examples the main attention moves broadly left to right with the characters. There is also some attention on the blank area to the right of the word.

Limits: synthetic images, random words, one seed, and one held-out font per script. Sections 1–19 of the notebook took about 37 minutes. Sections 20–21 (equal updates) were run afterwards in a separate session, using the saved weights of the earlier models, and took about 64 minutes.
