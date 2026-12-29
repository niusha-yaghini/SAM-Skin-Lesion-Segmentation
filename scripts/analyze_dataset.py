"""Summarize development splits only, without reading any image or mask files."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def summarize(rows):
    groups, report = {}, {}
    for split in ("train", "validation"):
        group = [r for r in rows if r["split"] == split and r["status"] == "PASS"]
        if not group:
            raise ValueError(f"No valid {split} records")
        w, h, area = np.array([(int(r["width"]), int(r["height"]), float(r["lesion_fraction"]))
                               for r in group]).T
        if not np.isfinite(area).all() or np.any((area < 0) | (area > 1) | (w <= 0) | (h <= 0)):
            raise ValueError(f"Invalid dimensions or lesion fraction in {split}")
        values = dict(width=w, height=h, aspect=w/h, lesion_pct=100*area)
        groups[split] = values
        stats = {name: dict(zip(("min", "q1", "median", "q3", "max"),
                                np.percentile(v, [0, 25, 50, 75, 100]).tolist()))
                 for name, v in values.items()}
        stats.update(count=len(group), resolutions=len(set(zip(w, h))),
                     foreground_pixel_pct=float(np.average(area * 100, weights=w*h)),
                     area_bins=[int((area < .05).sum()), int(((area >= .05) & (area < .5)).sum()),
                                int((area >= .5).sum())])
        report[split] = stats
    return groups, report


def plot(groups):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    size, ratio, hist, box = axes.flat
    ratios = np.concatenate([v["aspect"] for v in groups.values()])
    edges = np.histogram_bin_edges(ratios, bins=24)
    for i, (split, v) in enumerate(groups.items()):
        color = ("#146e86", "#ce5928")[i]
        area = v["lesion_pct"]
        label = f"{split} (n={len(area)})"
        size.scatter(v["width"], v["height"], color=color, s=16, alpha=.5, label=label)
        for ax, data, bins in [(hist, area, np.linspace(0, 100, 21)), (ratio, v["aspect"], edges)]:
            ax.hist(data, bins=bins, weights=np.full(len(area), 100/len(area)),
                    color=color, alpha=.6, label=label)
        box.boxplot(area, positions=[i], widths=.45, patch_artist=True,
                    boxprops=dict(facecolor=color, alpha=.65), medianprops=dict(color="black"))
    box.set_xticks([0, 1], list(groups))
    size.set(title="Image dimensions", xlabel="Width (px)", ylabel="Height (px)")
    ratio.set(title="Aspect ratio", xlabel="Width / height", ylabel="Images (%)")
    hist.set(title="Lesion coverage", xlabel="Image area (%)", ylabel="Images (%)")
    box.set(title="Coverage by split", ylabel="Image area (%)")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        if ax is not box:
            ax.legend(frameon=False)
    return fig


def analyze(manifest, output):
    with manifest.open(encoding="utf8", newline="") as stream:
        groups, stats = summarize(list(csv.DictReader(stream)))
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    fig = plot(groups)
    fig.savefig(output / "distributions.png", dpi=140)
    return stats, fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/data/manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/eda"))
    args = parser.parse_args()
    stats, fig = analyze(args.manifest, args.output_dir)
    plt.close(fig)
    print(json.dumps(stats, indent=2))
