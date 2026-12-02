# GapScope

A controlled experiment on how image degradation affects glyph recognition.

At the strongest simulated degradation, the clean-trained recognizer scored 7% and the augmentation-trained recognizer scored 16%. On clean glyphs they scored 91% and 75%, respectively.

## Quickstart

Compare models trained on clean and degraded glyphs across five degradation levels.

```sh
uv sync --locked
uv run --locked gapscope demo
```

Run `bash run.sh` for checks followed by the demo.

[Clean and augmented training experiment](src/gapscope/experiment.py) · [Domain-gap evaluation tests](tests/test_gapscope.py)

## Demo output

![Recognition accuracy for clean and augmented training across degradation levels](docs/images/demo.png)

## The story it tells

Low-resource scripts have almost no labelled scans, so people train
recognisers on rendered text. Published work on an endangered-script OCR
reports exactly the trap: near-perfect accuracy on synthetic words, a steep
fall on real documents.

`gapscope` reproduces that trap in one minute on a laptop, with no GPU and no
download:

1. render clean glyphs (the "synthetic" domain)
2. degrade them with rotation, blur, low contrast, a lifted background and
   noise, at five severities (the stand-in for "real")
3. train **one model on clean glyphs only** and **one on degraded glyphs**
4. test both at every severity and plot the curve

```mermaid
flowchart LR
    A[Alphabet<br/>20 letters] --> B[Render clean glyphs<br/>random size and shift]
    B --> C[Clean training set]
    B --> D[Degrade at random<br/>severity 0 to 1]
    D --> E[Augmented training set]
    C --> F[Pipeline: scale, PCA, logistic regression]
    E --> G[Same pipeline]
    B --> H[Test glyphs at<br/>severity 0, .25, .5, .75, 1]
    H --> I[Degrade]
    F --> J[Accuracy per severity]
    G --> J
    I --> J
    J --> K[Gap report]
```

## Run it

```
severity  clean-trained                          augmented
    0.00  ###########################...  91%  ######################........  75%
    0.25  #######.......................  24%  ######################........  74%
    0.50  ###...........................   9%  ################..............  55%
    0.75  ##............................   7%  ##########....................  33%
    1.00  ##............................   7%  #####.........................  16%

gap of the clean-trained model: 84 percentage points (91% on clean, 7% at maximum simulated degradation)
augmentation change at maximum degradation: +9 percentage points
```

Two things to read off it:

- The clean-trained model collapses at the first sign of noise: 91% to 24% at
  severity 0.25. Clean accuracy told you nothing about this.
- Augmentation helps everywhere except the clean case, where it gives up some
  accuracy (75% vs 91%). That trade is real and worth seeing before you choose.

Custom runs:

```bash
uv run gapscope run --classes 10 --train-per-class 80 --seed 3 --out gap.json
```

## Transfer to handwritten digits

Training on degraded renders improved accuracy on handwritten digits from **25.77% (463/1,797)** to **29.77% (535/1,797)**. Even the better classifier missed seven digits in ten.

This separate experiment uses digits 0 through 9 for both training and evaluation. Both classifiers see the same 600 font renders, 60 per class. One sees each render clean, the other sees it degraded at a uniformly sampled severity. Both use the same scaling, PCA and logistic regression pipeline. All handwritten samples and their writers are held out from fitting. The benchmark takes the 8×8 intensity images bundled with scikit-learn, resizes each to 16×16 and centers it in the 28×28 training canvas.

| Training | Most frequent error | Count | Example dataset row (zero-based) |
| --- | --- | ---: | ---: |
| Clean renders | 6 classified as 8 | 149 | 6 |
| Clean renders | 4 classified as 8 | 146 | 4 |
| Degraded renders | 1 classified as 4 | 150 | 1 |
| Degraded renders | 5 classified as 9 | 106 | 15 |

Reproduce with `uv run --locked python examples/handwriting.py`. The [experiment](examples/handwriting.py) fixes render seed 0, degradation seed 1 and model seed 0. It uses no handwriting examples for training. These measurements cover one font and one preprocessing scheme on digits. They do not establish performance on handwritten letters or historical documents.

Data from E. Alpaydin and C. Kaynak, *Optical Recognition of Handwritten Digits* (1998), distributed under CC BY 4.0. [UCI dataset](https://doi.org/10.24432/C50P49)

## What it does not claim

- In the letter sweep, the evaluation domain is simulated degradation. The point is the
  shape of the curve, not the exact numbers.
- A linear model on pixels is deliberately simple. A CRNN or a vision-language
  model will degrade differently. The harness is the part meant to be reused:
  swap `build_model` in `experiment.py`.
- Letters of the Latin alphabet stand in for a low-resource script, because no
  font for one is bundled.
- Clean test images come from glyph variants (size and shift combinations) held
  out from training, so no test image is a copy of a training image.
- Single seed by default. Run several seeds before quoting a number.

## Layout

```
src/gapscope/render.py       clean glyphs
src/gapscope/degrade.py      the severity knob
src/gapscope/dataset.py      labelled sets and severity samplers
src/gapscope/experiment.py   the two models and the sweep
src/gapscope/cli.py          demo and run commands
tests/                       17 tests
```

```bash
uv run pytest -q && uv run ruff check .
```

## Credit

Motivated by published results on endangered-language OCR that fell from
near-perfect accuracy on synthetic data to much lower on real documents.
`gapscope` is an independent experiment written from that description.

[MIT licence](LICENSE)
