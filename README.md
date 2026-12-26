# Single-channel sEMG gesture recognition on ESP32-S3

**Mohammed Ibrahim · Rizvi College of Engineering, Mumbai**

Can a single forearm channel distinguish five hand commands on a microcontroller? This project fits an equal-weight vote and runs it on an ESP32-S3. The commands are Rest, Open, Close, Point and Thumbs-up. The firmware reports predictions over USB. It does not actuate a hand.

## Results from one participant

| Model or evaluation | Correct | Interpretation |
| --- | ---: | --- |
| Initial evaluation after electrode reattachment | 32/50 | Before targeted recording and model selection |
| 400 ms votes with either neural source | 46/50 | Two exploratory configurations |
| Selected 600 ms vote | 47/50 | Same recent trials reused during selection |
| Frozen vote across two periods | 87/100 | Centered replay, including the recent trials |
| Frozen vote across two periods | 85/100 | Rolling replay scored at the end of each hold |

![Centered accuracy for older and recent trials](results/period_comparison.png)

The V3-only vote and the BioPatRec-assisted vote both scored 80% on older trials and 94% on recent trials when fitted on the same recent recordings. These results cannot establish a benefit from pretraining or predict performance for another user.

![Recent confusion matrix. Three Thumbs-up trials were classified as Point](results/final_confusion.png)

All 50 ESP32-S3 replay labels matched Python. Median computation was **13.42 ms** per update (95th percentile 15.489 ms). Each update uses two seconds of signal plus filter context and advances by 100 ms. Computation excludes acquisition, transport and mechanical response.

## Quick start

Use Python 3.12 in a fresh virtual environment. Open this directory in VS Code with PlatformIO or run the following from the repository root.

~~~sh
python -m pip install -r requirements.txt
python train.py --demo
python -m platformio run -e gpio6_vote600
python figures.py
~~~

The demo generates synthetic waveforms, fits a local network, checks predictions on a second synthetic batch and writes the C++ model assets into model_exports/. Generate the assets before building. Each training run overwrites those assets. Run a clean PlatformIO build after changing the model because the forest is embedded by the assembler. The demo does not require a connected board. Synthetic results do not estimate EMG accuracy.

## Training on independent recordings

~~~sh
python train.py --train train.npz --test test.npz --layer hidden.npz
~~~

- Use disjoint sets of complete trials. Split by recording before extracting windows. Keep the evaluation file separate during model selection.
- Each NPZ contains numeric **holds** with shape (trials, samples), sampled at 500 Hz, and **labels**, one Unicode string per row. Use close, open, point, rest and thumbs_up. Include at least two training trials per class. Subtract each trial's median over the first 500 preparation samples before saving the hold. Include at least 1,120 hold samples, typically 1,500. For right-padded holds add a one-dimensional integer **lengths** array of valid sample counts.
- The optional hidden layer file contains **first** (7 by 16) and **bias** (16,) for a frozen ReLU layer trained on standardized features. Omit --layer to fit a local neural network. This fallback is distinct from the paper's V3-only vote, which used direct logistic regression in place of the neural branch.
- The original hidden layer used the [BioPatRec forearm data](https://github.com/biopatrec/biopatrec). The selected vote used the original source rather than the combined INTAN variant. Training the public source network and reproducing the entire model search are outside this release.

## Signal processing and firmware

The centered path extracts 1,000 samples for ten spectral bands and filters the hold to 100 Hz for fifteen overlapping 600 ms windows. Seven envelope features feed 120 Extra Trees and a neural representation with a fitted logistic head. The third branch uses shrinkage LDA on standardized log band powers. The largest mean class probability determines the command.

The PlatformIO target uses an ESP32-S3 with 16 MB flash and 8 MB PSRAM. The rolling path uses GPIO6, a 12-bit ADC, a startup baseline and a 1,110-sample buffer. At 460800 baud the live output fields are PRED, timestamp in microseconds, label, sample gap count and computation time in microseconds. This is a research prototype. The build test uses synthetic inputs only. No medical use or closed-loop safety has been validated.

## Reproducibility and access

The aggregate [summary](results/summary.json) regenerates both plots with figures.py. The published counts come from the original study, independently of the demo. In a private check, fitting this code on the original 75 training trials with the original hidden layer reproduced both embedded model assets byte-for-byte and matched all 50 archived device decisions.

Raw recordings, participant-specific parameters and third-party datasets are excluded. To request access, contact Mohammed Ibrahim at iammallickibrahim@gmail.com with the recording periods and intended research use. Requests are considered individually. The sole author was the sole participant and did not apply for prior institutional ethics approval or exemption.

## Citation and terms

Mohammed Ibrahim. *Single-Channel sEMG Gesture Recognition for a Low-Cost Hand Controller: Cross-Session Evaluation and ESP32-S3 Inference*. Research manuscript, 2026.

The MIT license covers original software in this repository. The separate manuscript, research recordings and third-party resources are outside that license. Dependencies retain their original licenses.
