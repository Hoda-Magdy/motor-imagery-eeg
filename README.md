# Motor imagery EEG

Imagining a hand movement changes the sensorimotor rhythm even when the hand does not move. Power in the mu band (about 8–12 Hz) and the beta band (about 13–30 Hz) usually falls over the contralateral motor cortex. That drop is event-related desynchronization.

This repository measures that pattern in the [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/) and decodes it with common spatial patterns (CSP) and linear discriminant analysis (LDA). The question comes from the Arabs in Neuro motor-imagery practical (Mohamed H. Zaky, 2023). The code here is a single, cross-validated pipeline.

## Question

For one subject, how well can scalp EEG separate:

- imagined left-hand movement from imagined right-hand movement
- the same contrast in the beta band, and in a joint mu–beta band
- rest from left-hand imagery, and rest from both hands together
- left-hand imagery from left-hand execution

## Result

Subject 1. Ten stratified shuffle-splits, 20% of trials held out, seed 42. The decoder sees 0–4 s after the cue. Each test fold is about eight trials, so the standard deviation across folds is wide; the mean is the number to read. Raw accuracy is the fraction of trials labeled correctly. Balanced accuracy gives every class the same weight, which matters once rest outnumbers the hands.

| Contrast | Band (Hz) | Accuracy | Balanced accuracy | Chance | Balanced chance |
| --- | --- | --- | --- | --- | --- |
| Left vs right imagery | 8–12 | 0.678 ± 0.177 | 0.680 ± 0.190 | 0.50 | 0.50 |
| Left vs right imagery | 13–30 | 0.656 ± 0.185 | 0.657 ± 0.184 | 0.50 | 0.50 |
| Left vs right imagery | 8–30 | 0.633 ± 0.166 | 0.635 ± 0.167 | 0.50 | 0.50 |
| Rest vs left imagery | 8–12 | 0.685 ± 0.105 | 0.619 ± 0.115 | 0.67 | 0.50 |
| Rest, left, and right imagery | 8–12 | 0.565 ± 0.104 | 0.494 ± 0.101 | 0.50 | 0.33 |
| Left imagery vs left execution | 8–12 | 0.411 ± 0.129 | 0.420 ± 0.130 | 0.50 | 0.50 |

Left versus right is above chance in the mu band and in the beta band. Widening the filter to 8–30 Hz does not beat mu alone, so a broader bandpass is not a substitute for keeping the two rhythms separate.

Rest versus left looks stronger until the class counts are included. Rest is 42 of 63 trials, so always answering "rest" already scores 0.67. Balanced accuracy is 0.62 against a chance of 0.50: the classes are not the same, and most of the raw accuracy is the imbalance. The three-class split has the same structure. Its raw accuracy is 0.56 against a majority chance of 0.50, while balanced accuracy is 0.49 against a uniform chance of 0.33.

Left-hand imagery and left-hand execution are not separated (0.41 ± 0.13).

The mu-band left-versus-right score, in a 0.5 s window stepped by 0.1 s, rises after the cue and returns toward chance after the task:

![Held-out accuracy across the trial](figures/accuracy_over_time.png)

## What the scalp shows

The hand area of sensorimotor cortex sits under **C3** (left hemisphere, right hand) and **C4** (right hemisphere, left hand). A textbook result is a drop in mu power over the contralateral electrode after the cue. That drop is induced: its phase is not locked to the cue, so the evoked average cancels it. The time-frequency plots are percent change from a pre-cue baseline (−1.5 to −0.5 s) on a 1–40 Hz copy of the signal.

With 21 trials a side, C3 and C4 are too noisy to claim a clean contralateral ERD from the single-channel maps. The whole-scalp decoder is the more stable summary of whether the classes differ.

![Left imagery at C3 and C4](figures/tfr_left.png)

![Right imagery at C3 and C4](figures/tfr_right.png)

The four CSP patterns below are the ones the mu-band decoder keeps. This picture is fit on every trial. The accuracy in the table is not: each fold refits the filters on its training trials only. The topography is mixed. CSP0 loads on the back of the head and CSP2 on the front, which is not a focal hand-area pattern. That is what 21 trials a side produce.

![CSP patterns for left versus right imagery, 8-12 Hz](figures/csp_patterns.png)

Evoked averages and single-trial spectra are written beside these files in `figures/`. The same numbers are in `results/scores.csv`.

## Pipeline

```mermaid
flowchart LR
  edf["EEGMMIDB EDF"] --> copy["Two filtered copies"]
  copy --> wide["1-40 Hz"]
  copy --> band["8-12, 13-30, or 8-30 Hz"]
  wide --> phys["Evoked, spectrum, time-frequency"]
  band --> epochs["Epochs, -2 to 6 s"]
  epochs --> csp["CSP log-variance, refit each fold"]
  csp --> lda["LDA"]
  lda --> score["Held-out accuracy"]
```

| Choice | Value | Reason |
| --- | --- | --- |
| Imagery runs | 4, 8, 12 | T1 left fist, T2 right fist, T0 rest |
| Execution runs | 3, 7, 11 | Same hands, real movement |
| Epoch | −2 to 6 s, baseline −2 to −1 s | Cue at 0, task lasts about 4 s |
| Decoder window | 0–4 s | The cued movement, not the baseline |
| CSP | 4 components, Ledoit-Wolf, log variance | Stable covariance on short trials |
| Validation | 10 stratified shuffle-splits, 20% test, seed 42 | Every class stays in both sides of a split |
| Sliding score | 0.5 s window, 0.1 s step | Shows when the classes separate |
| Excluded subjects | 88, 92, 100, 104 | Damaged files, or too few trials, in the original practical |

Imagery versus execution uses only the left fist (annotation T1) from each recording. Both files call that event T1, so the label has to be the task. Concatenating the files and keeping the original left/right codes would still be a left-versus-right decoder.

## Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m unittest tests.test_metrics
python -m mi_bci --subject 1
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

The first run downloads the EDF files into the MNE data directory. Figures land in `figures/` and the table in `results/scores.csv`. The walkthrough is `notebooks/motor_imagery.ipynb`.

```bash
python -m mi_bci --subject 1 --skip-figures
python -m mi_bci --subject 2 --splits 10 --seed 42
```

## Layout

```
mi_bci/            loading, epochs, CSP + LDA, figures
notebooks/         narrative walkthrough
tests/             label mapping and chance level
figures/           plots written by the script
results/scores.csv cross-validated scores
```

## Data and license

The recordings are the EEG Motor Movement/Imagery Dataset, released through PhysioNet. Cite Schalk et al. (2004) and Goldberger et al. (2000) if you use them. They are not covered by the MIT license on this repository.

Subjects 88, 92, and 100 had damaged recordings in the original practical, and subject 104 had too few left- and right-hand trials. `load_raw` refuses those four ids.

## References

- Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). BCI2000: A general-purpose brain-computer interface (BCI) system. *IEEE Transactions on Biomedical Engineering*, 51(6), 1034–1043.
- Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215–e220.
- Pfurtscheller, G., & Lopes da Silva, F. H. (1999). Event-related EEG/MEG synchronization and desynchronization: basic principles. *Clinical Neurophysiology*, 110(11), 1842–1857.
- Ramoser, H., Müller-Gerking, J., & Pfurtscheller, G. (2000). Optimal spatial filtering of single trial EEG during imagined hand movement. *IEEE Transactions on Rehabilitation Engineering*, 8(4), 441–446.
- Zaky, M. H., Khedr, M. E., & Nasser, A. A. (2016). Effect of extensive training load on the classification accuracy for a three class motor imagery based brain-computer interface. *International Conference on Advances in Computational Tools for Engineering Applications (ACTEA)*.
- MNE-Python CSP example: <https://mne.tools/stable/auto_examples/decoding/decoding_csp_eeg.html>
