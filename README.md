# Single-channel sEMG gesture recognition on ESP32-S3

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25649539.svg)](https://doi.org/10.5281/zenodo.25649539)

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

## Build the study model

Download the [v1.0.0 ESP32 inference weights](https://github.com/IbrahimXfuego/single-channel-emg-esp32/releases/download/v1.0.0/esp32-vote600-inference-v1.zip) and extract the archive beside `platformio.ini`. Back up any locally trained files first. Check that `model_exports/` contains both `vote600.bin` (forest) and `vote600.hpp` (signal processing constants, scalers and classifier weights). The binary contains tree nodes and cannot be flashed separately.

Using Python 3.12 in a fresh virtual environment, run these commands from the project root.

~~~sh
python -m pip install -r requirements.txt
python -m platformio run -e gpio6_vote600 -t clean
python -m platformio run -e gpio6_vote600
~~~

This builds the study classifier without retraining. The weights were personalized to one participant. Replaying the published trials also requires the private recordings. See the [verification hashes](results/model-checksums.md).

## Synthetic demo

Use a separate working copy for this demo. It overwrites the study weights. Open the directory in VS Code with PlatformIO or run the following from the repository root.

~~~sh
python -m pip install -r requirements.txt
python train.py --demo
python -m platformio run -e gpio6_vote600
python figures.py
~~~

The demo generates synthetic waveforms, fits a local network, checks predictions on a second synthetic batch and writes the C++ model assets into model_exports/. Generate the assets before building. Each training run overwrites those assets. Run a clean PlatformIO build after changing the model because the forest is embedded by the assembler. The demo does not require a connected board. Synthetic results do not estimate EMG accuracy.

## Recording your own dataset

This guide covers the five hand commands used in the final model. The published firmware streams predictions. To collect training data, use a separate recorder that logs raw samples from a single sEMG envelope channel. Before recording from anyone, including yourself, confirm the applicable ethics, consent and electrical safety requirements.

1. **Set up the recording.** Sample the forearm envelope at 500 Hz. The study used 12-bit ADC readings. Record the session, trial number, gesture, phase, sample index, ADC value and timestamp for each sample. Document the arm, sensor position and gain for each session.
2. **Run one round.** Cue `rest`, `open`, `close`, `point` and `thumbs_up` once each. For every cue, record 2 seconds of relaxed preparation, 3 seconds holding the requested gesture and 4 seconds of relaxation. For `rest`, keep the hand relaxed throughout. One round takes 45 seconds.
3. **Separate training and evaluation.** For a five-command calibration run, record five rounds (25 trials). Reserve ten separate rounds (50 trials) for testing. To measure performance after reattachment, collect the test rounds in a separate session after reapplying the electrodes. Finish model selection before scoring those trials.
4. **Prepare each trial.** Check for missing samples and labels. Convert the ADC values to floating point and subtract the median of the first 500 preparation samples from the hold. Save the complete corrected hold with its gesture label. Keep the original recordings private.
5. **Save the two sets** as `train.npz` and `test.npz` using the format below. Keep all windows from each trial in the same set.

This procedure gives a balanced calibration and test set. The paper's exploratory 94% result also used 50 additional targeted training trials and reused the evaluation trials for model selection.

## Training on independent recordings

To train using only your own recordings, run the first command. Use the second command instead if you have a compatible pretrained layer.

~~~sh
python train.py --train train.npz --test test.npz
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

To collect and label your own EMG data, follow the [recording steps](#recording-your-own-dataset), then use the [training instructions](#training-on-independent-recordings). The release includes the fitted ESP32 parameters. Raw recordings, the training checkpoint and third-party datasets are excluded.

## Study ethics

The sole author was the sole participant and did not apply for prior institutional ethics approval or exemption.

## Citation and terms

Mohammed Ibrahim (2026). *Single-Channel sEMG Gesture Recognition for a Low-Cost Hand Controller: Cross-Session Evaluation and ESP32-S3 Inference*. Zenodo, Preprint, v1.0.

https://doi.org/10.5281/zenodo.25649539

The MIT license covers original software in this repository. The separate manuscript, research recordings and third-party resources are outside that license. Dependencies retain their original licenses.