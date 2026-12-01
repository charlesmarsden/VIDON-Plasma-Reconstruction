"""Data audit: check every shot file, then compare the stored fields with Maxwell's equations."""

import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .data import CHANNELS, load_shot, load_splits
from .operators import METERS_PER_CM, TESLA_PER_GAUSS, compute_current_density, compute_divergence, derivative

JY_TOLERANCE = 1e-3  # MA/m^2, largest accepted RMS of stored JY plus JY from B


def compute_reference_fields(shot):
    """Return JY derived from B (MA/m^2) and the divergence of B (G/cm), both on the interior grid."""
    BR, BZ = shot.B[..., 0], shot.B[..., 1]
    JY_from_B = 1e-6 * compute_current_density(
        BR * TESLA_PER_GAUSS, BZ * TESLA_PER_GAUSS, shot.R * METERS_PER_CM, shot.Z * METERS_PER_CM
    )
    return JY_from_B, compute_divergence(BR, BZ, shot.R, shot.Z)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def plot_example(shot, frame, path):
    """Plot the three field components, both currents and the divergence for one frame."""
    JY_from_B, divergence = compute_reference_fields(shot)
    interior_R, interior_Z = shot.R[1:-1], shot.Z[1:-1]
    JY_limit = np.abs(shot.JY[frame]).max()
    panels = [
        ("BR (G)", shot.B[frame, :, :, 0], shot.R, shot.Z, None),
        ("BZ (G)", shot.B[frame, :, :, 1], shot.R, shot.Z, None),
        ("BY (G)", shot.B[frame, :, :, 2], shot.R, shot.Z, None),
        ("JY stored (MA/m²)", shot.JY[frame], shot.R, shot.Z, JY_limit),
        ("JY from B (MA/m²)", JY_from_B[frame], interior_R, interior_Z, JY_limit),
        ("Divergence of B (G/cm)", divergence[frame], interior_R, interior_Z, None),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    for axis, (title, values, R, Z, limit) in zip(axes.flat, panels):
        limit = limit or np.abs(values).max()
        image = axis.pcolormesh(Z, R, values, cmap="RdBu_r", vmin=-limit, vmax=limit, shading="nearest")
        figure.colorbar(image, ax=axis)
        axis.set_title(title)
    for axis in axes[-1]:
        axis.set_xlabel("Z (cm)")
    for axis in axes[:, 0]:
        axis.set_ylabel("R (cm)")
    figure.suptitle(f"Shot {shot.shot_id} at {shot.time[frame]} μs")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def run_audit(config, data_root):
    splits = load_splits(config["paths"]["splits"])
    start, stop = config["time_window_us"]
    time = np.arange(start, stop + 1, config["time_step_us"])

    problems = {}  # shot_id -> reason, for shots in the split
    n_values = 0
    n_nonfinite = np.zeros(len(CHANNELS), dtype=int)
    n_zero = np.zeros(len(CHANNELS), dtype=int)
    train_records = []  # one dictionary of statistics per training shot
    first_shot = example_shot = None

    shots = [(split_name, shot_id) for split_name, shot_ids in splits.items() for shot_id in shot_ids]
    for index, (split_name, shot_id) in enumerate(shots):
        if index % 100 == 0:
            print(f"shot {index} of {len(shots)}", flush=True)
        try:
            shot = load_shot(data_root, shot_id, time, config["grid_shape"])
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            problems[shot_id] = str(error)
            continue
        if first_shot is None:
            first_shot = shot
        if not (np.array_equal(shot.R, first_shot.R) and np.array_equal(shot.Z, first_shot.Z)):
            problems[shot_id] = "grid differs from the first shot"
            continue

        channels = np.concatenate([shot.B, shot.JY[..., None]], axis=-1).reshape(-1, len(CHANNELS))
        nonfinite = np.count_nonzero(~np.isfinite(channels), axis=0)
        zero = np.count_nonzero(channels == 0, axis=0)
        n_values += len(channels)
        n_nonfinite += nonfinite
        n_zero += zero

        JY_from_B, divergence = compute_reference_fields(shot)
        JY = shot.JY[:, 1:-1, 1:-1]
        JY_residual = rms(JY + JY_from_B)
        reasons = []
        if nonfinite.any():
            reasons.append(f"{nonfinite.sum()} non-finite values")
        if zero.any():
            reasons.append(f"{zero.sum()} values are exactly zero")
        if JY_residual > JY_TOLERANCE:
            reasons.append("stored JY does not match the curl of B")
        if np.abs(shot.B).max() > config["max_abs_B_gauss"]:
            reasons.append(f"B exceeds {config['max_abs_B_gauss']} G")
        if reasons:
            problems[shot_id] = "; ".join(reasons)
            continue

        # Statistics of the values use training shots only.
        if split_name != "train":
            continue
        if example_shot is None:
            example_shot = shot
        axial = derivative(shot.B[..., 1], shot.Z, axis=-1)[:, 1:-1, :]
        radial = divergence - axial
        slope, _ = np.polyfit(JY_from_B.ravel(), JY.ravel(), 1)
        train_records.append(
            {
                "mean": channels.mean(axis=0, dtype=np.float64),
                "mean_square": np.square(channels, dtype=np.float64).mean(axis=0),
                "minimum": channels.min(axis=0),
                "maximum": channels.max(axis=0),
                "slope": slope,
                "rms_JY_residual": JY_residual,
                "rms_JY": rms(JY),
                "rms_divergence": rms(divergence),
                "rms_radial": rms(radial),
                "rms_axial": rms(axial),
                "correlation_radial_axial": np.corrcoef(radial.ravel(), axial.ravel())[0, 1],
            }
        )

    records = {key: np.array([record[key] for record in train_records]) for key in train_records[0]}
    mean = records["mean"].mean(axis=0)
    std = np.sqrt(records["mean_square"].mean(axis=0) - mean**2)
    minimum = records["minimum"].min(axis=0)
    maximum = records["maximum"].max(axis=0)

    def percentile_row(label, key):
        low, median, high = np.percentile(records[key], [5, 50, 95])
        return f"| {label} | {median:.4g} | {low:.4g} | {high:.4g} |"

    R, Z = first_shot.R, first_shot.Z
    lines = [
        "# Data audit",
        "",
        "Generated by `python -m flare_reconstruction audit`.",
        "",
        "## Shots",
        "",
        "| Split | Shots | Frames |",
        "|---|---:|---:|",
        *[f"| {name} | {len(shot_ids)} | {len(shot_ids) * len(time)} |" for name, shot_ids in splits.items()],
        "",
        f"Shots excluded in the configuration: {len(config['excluded_shots'])}",
        "",
        *[f"- {shot_id}: {reason}" for shot_id, reason in config["excluded_shots"].items()],
        "",
        f"Shots in the splits with problems: {len(problems)}",
        "",
        *[f"- {shot_id}: {reason}" for shot_id, reason in problems.items()],
        "",
        "## Layout",
        "",
        "- Raw files: `<channel>_cropped_05us/shot<id>.npz` with `field[time, R, Z]`, `T` (s), `R` (cm), `Z` (cm).",
        "- Loaded as `B[time, R, Z, component]` with components BR, BZ, BY, and `JY[time, R, Z]`.",
        f"- Time: {time[0]} to {time[-1]} μs, {len(time)} frames, step {config['time_step_us']} μs.",
        f"- R: {R[0]:.3f} to {R[-1]:.3f} cm, {len(R)} points, "
        f"spacing {np.diff(R).min():.4f} to {np.diff(R).max():.4f} cm.",
        f"- Z: {Z[0]:.3f} to {Z[-1]:.3f} cm, {len(Z)} points, "
        f"spacing {np.diff(Z).min():.4f} to {np.diff(Z).max():.4f} cm.",
        "",
        "## Values in every readable shot",
        "",
        "| Channel | Values | Non-finite | Exactly zero |",
        "|---|---:|---:|---:|",
        *[f"| {channel} | {n_values} | {n_nonfinite[i]} | {n_zero[i]} |" for i, channel in enumerate(CHANNELS)],
        "",
        "## Channel statistics, training shots",
        "",
        "Units as assumed: B in gauss, JY in MA/m².",
        "",
        "| Channel | Mean | Standard deviation | Minimum | Maximum |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {channel} | {mean[i]:.4g} | {std[i]:.4g} | {minimum[i]:.4g} | {maximum[i]:.4g} |"
            for i, channel in enumerate(CHANNELS)
        ],
        "",
        "## Reference checks, training shots, interior grid",
        "",
        "JY from B is (dBR/dZ - dBZ/dR) / mu_0 with B in gauss and R, Z in cm, converted to MA/m².",
        "A slope of -1 with a residual near zero means the stored JY is the negative of this curl in those units.",
        "The divergence is (1/R) d(R BR)/dR + dBZ/dZ; its two terms have correlation -1 when it vanishes.",
        "Each row summarises one value per training shot.",
        "",
        "| Quantity | Median | 5th percentile | 95th percentile |",
        "|---|---:|---:|---:|",
        percentile_row("Slope of stored JY against JY from B", "slope"),
        percentile_row("RMS of stored JY plus JY from B (MA/m²)", "rms_JY_residual"),
        percentile_row("RMS of stored JY (MA/m²)", "rms_JY"),
        percentile_row("RMS of divergence of B (G/cm)", "rms_divergence"),
        percentile_row("RMS of (1/R) d(R BR)/dR (G/cm)", "rms_radial"),
        percentile_row("RMS of dBZ/dZ (G/cm)", "rms_axial"),
        percentile_row("Correlation of the two divergence terms", "correlation_radial_axial"),
        "",
        f"![Example frame]({Path(config['paths']['audit_figure']).name})",
        "",
    ]
    plot_example(example_shot, len(time) // 2, config["paths"]["audit_figure"])
    Path(config["paths"]["audit_report"]).write_text("\n".join(lines))
    print(f"wrote {config['paths']['audit_report']} and {config['paths']['audit_figure']}")
