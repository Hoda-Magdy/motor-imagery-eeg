"""Load EEGMMIDB, plot sensorimotor rhythms, and decode with CSP + LDA.

Physiology plots (evoked response, single-trial spectra, time-frequency)
are made from a 1–40 Hz copy of the signal. Common spatial patterns are
fit on a narrower band (mu, beta, or both), because a spatial filter
estimated inside the band of interest is the usual motor-imagery decoder.

Reported accuracy always refits CSP inside each training fold. A pattern
map fit on every trial is only a picture of the topography.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import mne
import numpy as np
from mne.channels import make_standard_montage
from mne.datasets import eegbci
from mne.decoding import CSP
from mne.io import concatenate_raws, read_raw_edf
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline

from mi_bci.metrics import codes_to_labels, majority_chance

# BCI2000 motor imagery / motor execution runs in EEGMMIDB.
# T1 is the left fist and T2 is the right fist. T0 is rest.
MI_RUNS = [4, 8, 12]
ME_RUNS = [3, 7, 11]

# Subjects called out in the original practical: damaged files, or almost
# no left/right imagery trials. Subject 1, the default here, is not one of them.
EXCLUDED_SUBJECTS = (88, 92, 100, 104)

SENSORIMOTOR = ("C3", "C4")
TASK_WINDOW = (0.0, 4.0)
EPOCH_WINDOW = (-2.0, 6.0)
BASELINE = (-2.0, -1.0)

CONTRASTS = (
    {
        "name": "left vs right imagery",
        "band": (8.0, 12.0),
        "kind": "imagery",
        "events": {"T1": "left", "T2": "right"},
    },
    {
        "name": "left vs right imagery",
        "band": (13.0, 30.0),
        "kind": "imagery",
        "events": {"T1": "left", "T2": "right"},
    },
    {
        "name": "left vs right imagery",
        "band": (8.0, 30.0),
        "kind": "imagery",
        "events": {"T1": "left", "T2": "right"},
    },
    {
        "name": "rest vs left imagery",
        "band": (8.0, 12.0),
        "kind": "imagery",
        "events": {"T0": "rest", "T1": "left"},
    },
    {
        "name": "rest vs left vs right imagery",
        "band": (8.0, 12.0),
        "kind": "imagery",
        "events": {"T0": "rest", "T1": "left", "T2": "right"},
    },
    {
        "name": "left imagery vs left execution",
        "band": (8.0, 12.0),
        "kind": "imagery_vs_execution",
        "events": {"T1": "left"},
    },
)


def load_raw(subject: int, runs: list[int]) -> mne.io.BaseRaw:
    """Read and concatenate EEGMMIDB runs. Channel names follow the 10-05 montage."""
    if subject in EXCLUDED_SUBJECTS:
        raise ValueError(
            f"Subject {subject} is excluded: the practical flagged this "
            "recording as damaged or too short to score."
        )
    # update_path writes the data location into the MNE config without a prompt.
    fnames = eegbci.load_data(subject, runs, update_path=True)
    print(f"Subject {subject}, runs {runs}")
    for name in fnames:
        print(f"  {name}")
    raw = concatenate_raws(
        [read_raw_edf(name, preload=True, verbose="error") for name in fnames]
    )
    eegbci.standardize(raw)
    raw.set_montage(make_standard_montage("colin27_1005"), on_missing="warn")
    return raw


def bandpass(raw: mne.io.BaseRaw, low_hz: float, high_hz: float) -> mne.io.BaseRaw:
    """Return a filtered copy. The original recording is left unchanged."""
    filtered = raw.copy()
    filtered.filter(
        low_hz,
        high_hz,
        fir_design="firwin",
        skip_by_annotation="edge",
        verbose="error",
    )
    return filtered


def make_epochs(
    raw: mne.io.BaseRaw,
    annotation_map: dict[str, str],
    tmin: float = EPOCH_WINDOW[0],
    tmax: float = EPOCH_WINDOW[1],
    baseline: tuple[float, float] | None = BASELINE,
) -> mne.Epochs:
    """Cut trials.

    ``annotation_map`` maps a BCI2000 description (T0, T1, T2) onto a class
    name. A constant shift of the time series does not change variance, so
    the baseline step matters for the evoked plot and not for CSP.
    """
    event_codes = {annotation: index + 1 for index, annotation in enumerate(annotation_map)}
    class_id = {annotation_map[annotation]: event_codes[annotation] for annotation in annotation_map}
    events, _ = mne.events_from_annotations(raw, event_id=event_codes, verbose="error")
    picks = mne.pick_types(
        raw.info, meg=False, eeg=True, stim=False, eog=False, exclude="bads"
    )
    epochs = mne.Epochs(
        raw,
        events,
        event_id=class_id,
        tmin=tmin,
        tmax=tmax,
        proj=False,
        picks=picks,
        baseline=baseline,
        preload=True,
        reject_by_annotation=True,
        verbose="error",
    )
    print(
        f"  {low_high(raw)} epochs: {len(epochs)} "
        f"({_counts(epochs)}) | dropped {epochs.drop_log_stats():.1f}%"
    )
    return epochs


def low_high(raw: mne.io.BaseRaw) -> str:
    low = raw.info.get("highpass")
    high = raw.info.get("lowpass")
    if low is None or high is None:
        return "unfiltered"
    return f"{low:g}-{high:g} Hz"


def _counts(epochs: mne.Epochs) -> str:
    return ", ".join(f"{name}={len(epochs[name])}" for name in epochs.event_id)


def combine_epochs(first: mne.Epochs, second: mne.Epochs, name_a: str, name_b: str) -> mne.Epochs:
    """Stack two one-class epoch sets into a two-class problem."""
    left = first.copy()
    right = second.copy()
    left.events[:, 2] = 1
    right.events[:, 2] = 2
    left.event_id = {name_a: 1}
    right.event_id = {name_b: 2}
    combined = mne.concatenate_epochs([left, right], verbose="error")
    print(f"  combined epochs: {len(combined)} ({_counts(combined)})")
    return combined


def labels_for(epochs: mne.Epochs) -> np.ndarray:
    return codes_to_labels(epochs.events[:, 2], epochs.event_id)


def epoch_data(epochs: mne.Epochs) -> np.ndarray:
    try:
        data = epochs.get_data(copy=True)
    except TypeError:
        data = epochs.get_data()
    return np.asarray(data)


def _csp(n_components: int) -> CSP:
    # Ledoit-Wolf shrinkage keeps the covariance invertible on short trials.
    return CSP(n_components=n_components, reg="ledoit_wolf", log=True, norm_trace=False)


def fit_csp(
    epochs: mne.Epochs,
    n_components: int = 4,
    tmin: float = TASK_WINDOW[0],
    tmax: float = TASK_WINDOW[1],
) -> CSP:
    """Fit CSP on every trial in the task window. For topography only."""
    y = labels_for(epochs)
    _check_classes(epochs, y)
    cropped = epochs.copy().crop(tmin=tmin, tmax=tmax)
    model = _csp(n_components)
    model.fit(epoch_data(cropped), y)
    return model


def decode(
    epochs: mne.Epochs,
    n_components: int = 4,
    tmin: float = TASK_WINDOW[0],
    tmax: float = TASK_WINDOW[1],
    n_splits: int = 10,
    test_size: float = 0.2,
    seed: int = 42,
    window: float = 0.5,
    step: float = 0.1,
) -> dict:
    """CSP + LDA with shuffle-split cross-validation, plus a sliding window.

    The sliding-window curve refits CSP on the task window of each training
    fold, then scores every ``window`` of the held-out trials.
    """
    y = labels_for(epochs)
    _check_classes(epochs, y)
    train = epochs.copy().crop(tmin=tmin, tmax=tmax)
    x_train = epoch_data(train)
    x_full = epoch_data(epochs)
    # Stratified splits keep every class in both sides of the split.
    cv = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    pipeline = Pipeline([("csp", _csp(n_components)), ("lda", LinearDiscriminantAnalysis())])
    scored = cross_validate(
        pipeline,
        x_train,
        y,
        cv=cv,
        n_jobs=1,
        scoring={"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy"},
    )
    scores = scored["test_accuracy"]
    balanced = scored["test_balanced_accuracy"]

    sfreq = float(epochs.info["sfreq"])
    width = int(sfreq * window)
    hop = max(int(sfreq * step), 1)
    if width >= x_full.shape[2]:
        raise ValueError(
            f"Window of {width} samples is longer than an epoch of {x_full.shape[2]} samples"
        )
    starts = np.arange(0, x_full.shape[2] - width, hop)
    folds = []
    for train_idx, test_idx in cv.split(x_train, y):
        spatial = _csp(n_components)
        lda = LinearDiscriminantAnalysis()
        spatial.fit(x_train[train_idx], y[train_idx])
        lda.fit(spatial.transform(x_train[train_idx]), y[train_idx])
        held = []
        y_test = y[test_idx]
        for start in starts:
            features = spatial.transform(x_full[test_idx][:, :, start : start + width])
            held.append(lda.score(features, y_test))
        folds.append(held)
    folds = np.asarray(folds, dtype=float)
    times = (starts + width / 2.0) / sfreq + float(epochs.tmin)
    return {
        "scores": scores,
        "accuracy": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=1) if len(scores) > 1 else 0.0),
        "balanced_accuracy": float(np.mean(balanced)),
        "balanced_std": float(np.std(balanced, ddof=1) if len(balanced) > 1 else 0.0),
        "chance": majority_chance(y),
        "balanced_chance": 1.0 / len(np.unique(y)),
        "times": times,
        "window_mean": folds.mean(axis=0),
        "window_std": folds.std(axis=0, ddof=1) if folds.shape[0] > 1 else np.zeros(folds.shape[1]),
        "n_epochs": int(len(epochs)),
        "counts": {name: int(len(epochs[name])) for name in epochs.event_id},
        "n_splits": int(n_splits),
        "seed": int(seed),
    }


def _check_classes(epochs: mne.Epochs, y: np.ndarray) -> None:
    counts = {name: int(len(epochs[name])) for name in epochs.event_id}
    if len(np.unique(y)) < 2:
        raise RuntimeError(f"Need at least two classes to decode, got {counts}")
    short = {name: count for name, count in counts.items() if count < 2}
    if short:
        raise RuntimeError(f"Need at least 2 epochs in every class, got {counts}")


def epochs_for_contrast(raw_mi: mne.io.BaseRaw, raw_me: mne.io.BaseRaw, spec: dict) -> mne.Epochs:
    low, high = spec["band"]
    print(f"\n{spec['name']} | {low:g}-{high:g} Hz")
    if spec["kind"] == "imagery":
        return make_epochs(bandpass(raw_mi, low, high), spec["events"])
    if spec["kind"] == "imagery_vs_execution":
        # Both recordings use T1 for the left fist. Keep only that annotation
        # from each task, then label the rows by task rather than by hand.
        print("  imagery recording")
        imagery = make_epochs(bandpass(raw_mi, low, high), {"T1": "imagery"})
        print("  execution recording")
        execution = make_epochs(bandpass(raw_me, low, high), {"T1": "execution"})
        if imagery.ch_names != execution.ch_names or len(imagery.times) != len(execution.times):
            raise RuntimeError(
                "Imagery and execution epochs do not share channels and samples: "
                f"{len(imagery.ch_names)} vs {len(execution.ch_names)} channels, "
                f"{len(imagery.times)} vs {len(execution.times)} samples"
            )
        return combine_epochs(imagery, execution, "imagery", "execution")
    raise ValueError(f"Unknown contrast kind {spec['kind']!r}")


def format_table(rows: list[dict]) -> str:
    header = (
        f"{'contrast':<32} {'band':<8} {'accuracy':>14} {'balanced':>14} "
        f"{'chance':>7} {'bal. chance':>11}  epochs"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        band = f"{row['low_hz']:g}-{row['high_hz']:g}"
        score = f"{row['accuracy']:.3f} ± {row['std']:.3f}"
        balanced = f"{row['balanced_accuracy']:.3f} ± {row['balanced_std']:.3f}"
        lines.append(
            f"{row['contrast']:<32} {band:<8} {score:>14} {balanced:>14} "
            f"{row['chance']:>7.3f} {row['balanced_chance']:>11.3f}  {row['counts']}"
        )
    return "\n".join(lines)


def write_scores(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "contrast",
        "low_hz",
        "high_hz",
        "accuracy",
        "std",
        "balanced_accuracy",
        "balanced_std",
        "chance",
        "balanced_chance",
        "n_epochs",
        "counts",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "accuracy": f"{row['accuracy']:.6f}",
                    "std": f"{row['std']:.6f}",
                    "balanced_accuracy": f"{row['balanced_accuracy']:.6f}",
                    "balanced_std": f"{row['balanced_std']:.6f}",
                    "chance": f"{row['chance']:.6f}",
                    "balanced_chance": f"{row['balanced_chance']:.6f}",
                }
            )
    print(f"Wrote {path}")


def _figures(plot):
    if plot is None:
        return []
    if isinstance(plot, dict):
        found = []
        for value in plot.values():
            found.extend(_figures(value))
        return found
    if isinstance(plot, (list, tuple)):
        found = []
        for value in plot:
            found.extend(_figures(value))
        return found
    return [plot]


def _save(plot, path: Path) -> None:
    import matplotlib.pyplot as plt

    figures = _figures(plot)
    if not figures:
        raise RuntimeError(f"No figure was returned for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    figures[0].savefig(path, dpi=150, bbox_inches="tight")
    print(f"Wrote {path}")
    for figure in figures:
        plt.close(figure)


def plot_sensors(raw: mne.io.BaseRaw):
    return raw.plot_sensors(show_names=True, show=False)


def plot_evoked(epochs: mne.Epochs, pick: str):
    evokeds = {name: epochs[name].average() for name in epochs.event_id}
    return mne.viz.plot_compare_evokeds(evokeds, picks=pick, show=False)


def plot_spectra(epochs: mne.Epochs, picks=SENSORIMOTOR):
    """Mean of single-trial spectra.

    Averaging the trials first, then taking a spectrum, cancels mu and beta
    activity that is not phase-locked. Motor-imagery ERD is induced, so the
    spectrum has to be estimated trial by trial and averaged after that.
    """
    figures = []
    for name in epochs.event_id:
        spectrum = epochs[name].compute_psd(
            fmin=1.0, fmax=40.0, picks=list(picks), verbose="error"
        )
        figure = spectrum.average().plot(show=False)
        figure.suptitle(f"{name}: mean single-trial spectrum")
        figures.append(figure)
    return figures


def plot_tfr(epochs: mne.Epochs, picks=SENSORIMOTOR):
    """Percent change in power at C3 and C4, relative to a pre-cue baseline."""
    import matplotlib.pyplot as plt

    freqs = np.arange(6.0, 30.0, 1.0)
    cycles = freqs / 2.0
    figures = []
    for name in epochs.event_id:
        power = mne.time_frequency.tfr_morlet(
            epochs[name],
            freqs=freqs,
            n_cycles=cycles,
            picks=list(picks),
            return_itc=False,
            average=True,
            n_jobs=1,
            verbose="error",
        )
        figure, axes = plt.subplots(1, len(picks), figsize=(10.5, 3.6), sharey=True, squeeze=False)
        for axis, pick in zip(axes[0], picks):
            power.plot(
                picks=pick,
                axes=axis,
                baseline=(-1.5, -0.5),
                mode="percent",
                vlim=(-0.75, 0.75),
                colorbar=True,
                show=False,
            )
            axis.set_title(f"{name}, {pick}")
        figure.suptitle("Power change from the pre-cue baseline", y=1.02)
        figure.tight_layout()
        figures.append(figure)
    return figures


def plot_patterns(epochs: mne.Epochs, n_components: int = 4):
    model = fit_csp(epochs, n_components=n_components)
    # patterns_ stores every spatial vector. Plot only the components the decoder keeps.
    return model.plot_patterns(
        epochs.info,
        components=list(range(n_components)),
        ch_type="eeg",
        units="AU",
        size=2.0,
        nrows=1,
        ncols=n_components,
        show=False,
    )


def plot_confusion(epochs: mne.Epochs, n_components: int = 4, seed: int = 42, test_size: float = 0.2):
    """One held-out split, for a picture of the errors. Accuracy is reported from the full CV."""
    import matplotlib.pyplot as plt

    y = labels_for(epochs)
    x = epoch_data(epochs.copy().crop(tmin=TASK_WINDOW[0], tmax=TASK_WINDOW[1]))
    train_idx, test_idx = next(
        StratifiedShuffleSplit(1, test_size=test_size, random_state=seed).split(x, y)
    )
    pipeline = Pipeline([("csp", _csp(n_components)), ("lda", LinearDiscriminantAnalysis())])
    pipeline.fit(x[train_idx], y[train_idx])
    predicted = pipeline.predict(x[test_idx])
    names = list(epochs.event_id)
    matrix = confusion_matrix(y[test_idx], predicted, labels=list(range(len(names))))
    figure, axis = plt.subplots(figsize=(4.2, 4.0))
    ConfusionMatrixDisplay(matrix, display_labels=names).plot(ax=axis, colorbar=False)
    axis.set_title("One held-out split")
    figure.tight_layout()
    return figure


def plot_window_scores(result: dict, chance: float | None = None):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.2, 3.6))
    axis.plot(result["times"], result["window_mean"], color="#1f4e79", label="CSP + LDA")
    axis.fill_between(
        result["times"],
        result["window_mean"] - result["window_std"],
        result["window_mean"] + result["window_std"],
        color="#1f4e79",
        alpha=0.18,
        linewidth=0,
    )
    level = result["chance"] if chance is None else chance
    axis.axhline(level, color="0.3", linestyle="-", label=f"Majority chance ({level:.2f})")
    axis.axvline(0.0, color="0.15", linestyle="--", label="Cue")
    axis.set_xlabel("Time from cue (s)")
    axis.set_ylabel("Held-out accuracy")
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Classification score over time")
    axis.legend(frameon=False, loc="lower right")
    figure.tight_layout()
    return figure


def save_physiology(raw_mi: mne.io.BaseRaw, figures: Path) -> mne.Epochs:
    """Evoked response, spectra, and time-frequency plots from a 1–40 Hz copy."""
    print("\nPhysiology plots | 1-40 Hz | left vs right imagery")
    epochs = make_epochs(bandpass(raw_mi, 1.0, 40.0), {"T1": "left", "T2": "right"})
    missing = [name for name in SENSORIMOTOR if name not in epochs.ch_names]
    if missing:
        raise RuntimeError(f"Sensorimotor channels {missing} are not in {epochs.ch_names}")
    _save(plot_sensors(epochs), figures / "sensors.png")
    for pick in SENSORIMOTOR:
        _save(plot_evoked(epochs, pick), figures / f"evoked_{pick}.png")
    for name, figure in zip(epochs.event_id, plot_spectra(epochs)):
        _save(figure, figures / f"spectrum_{name}.png")
    for name, figure in zip(epochs.event_id, plot_tfr(epochs)):
        _save(figure, figures / f"tfr_{name}.png")
    return epochs


def save_decoder_figures(epochs: mne.Epochs, result: dict, figures: Path, seed: int) -> None:
    print("\nDecoder figures | 8-12 Hz | left vs right imagery")
    _save(plot_patterns(epochs), figures / "csp_patterns.png")
    _save(plot_confusion(epochs, seed=seed), figures / "confusion_left_right_mu.png")
    _save(plot_window_scores(result), figures / "accuracy_over_time.png")


def run(
    subject: int = 1,
    figures: Path | None = None,
    scores_path: Path | None = None,
    n_splits: int = 10,
    seed: int = 42,
) -> list[dict]:
    mne.set_log_level("WARNING")
    print(
        f"Motor imagery decode | subject {subject} | "
        f"{n_splits} stratified shuffle splits, test size 0.2, seed {seed}"
    )
    raw_mi = load_raw(subject, MI_RUNS)
    raw_me = load_raw(subject, ME_RUNS)
    print(
        f"Sampling rate {raw_mi.info['sfreq']:g} Hz | "
        f"{len(mne.pick_types(raw_mi.info, eeg=True))} EEG channels"
    )
    if figures is not None:
        save_physiology(raw_mi, figures)
    rows = []
    for spec in CONTRASTS:
        epochs = epochs_for_contrast(raw_mi, raw_me, spec)
        result = decode(epochs, n_splits=n_splits, seed=seed)
        low, high = spec["band"]
        row = {
            "contrast": spec["name"],
            "low_hz": low,
            "high_hz": high,
            "accuracy": result["accuracy"],
            "std": result["std"],
            "balanced_accuracy": result["balanced_accuracy"],
            "balanced_std": result["balanced_std"],
            "chance": result["chance"],
            "balanced_chance": result["balanced_chance"],
            "n_epochs": result["n_epochs"],
            "counts": _counts(epochs),
        }
        rows.append(row)
        print(
            f"  accuracy {row['accuracy']:.3f} ± {row['std']:.3f} "
            f"(majority chance {row['chance']:.3f}) | "
            f"balanced {row['balanced_accuracy']:.3f} ± {row['balanced_std']:.3f} "
            f"(chance {row['balanced_chance']:.3f}) | "
            f"epochs {row['n_epochs']} ({row['counts']}) | splits {n_splits}, seed {seed}"
        )
        if figures is not None and spec is CONTRASTS[0]:
            save_decoder_figures(epochs, result, figures, seed=seed)
    print("\n" + format_table(rows))
    if scores_path is not None:
        write_scores(rows, scores_path)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode motor imagery in EEGMMIDB subject recordings.")
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--scores", type=Path, default=Path("results") / "scores.csv")
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Only write the cross-validated scores.",
    )
    args = parser.parse_args()
    run(
        subject=args.subject,
        figures=None if args.skip_figures else args.figures,
        scores_path=args.scores,
        n_splits=args.splits,
        seed=args.seed,
    )
