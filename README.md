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
