from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "outputs" / "coco_4090_v2" / "profile_20261028.json"
DEFAULT_OUTPUT = ROOT / "docs" / "figures" / "lite_rcnn_v2_gpu_stage_latency"


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot recorded Lite R-CNN v2 CUDA-event stage medians.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Output path without extension; writes SVG and PNG")
    args = parser.parse_args()

    record = json.loads(args.source.read_text(encoding="utf-8"))
    stages = record["stages"]
    rows = [
        ("Input transform", stages["transform"]["cuda_ms_median"], "#4C78A8"),
        ("Backbone", stages["backbone"]["cuda_ms_median"], "#F58518"),
        ("RPN", stages["rpn"]["cuda_ms_median"], "#54A24B"),
        ("RoI heads", stages["roi_heads_total"]["cuda_ms_median"], "#E45756"),
    ]
    labels = [row[0] for row in rows]
    values = [float(row[1]) for row in rows]
    colors = [row[2] for row in rows]

    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    y = list(range(len(rows)))
    bars = ax.barh(y, values, color=colors, height=0.62, edgecolor="white", linewidth=1.0)
    ax.set_yticks(y, labels, fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.24)
    ax.set_xlabel("Median CUDA-event time (ms)", fontsize=13)
    ax.set_title("Lite R-CNN v2 | RTX 4090 module-stage timing", fontsize=17, weight="bold", pad=18)
    height, width = record["resolution"]
    detail = (f"{record['device']}  |  input {width}×{height}  |  batch 1  |  "
              f"{record['warmup']} warm-up + {record['iterations']} measured iterations")
    ax.text(0.0, 1.015, detail, transform=ax.transAxes, fontsize=10.5, color="#526174", va="bottom")
    for bar, value in zip(bars, values):
        ax.text(value + max(values) * 0.018, bar.get_y() + bar.get_height() / 2,
                f"{value:.3f} ms", va="center", fontsize=12, weight="bold", color="#263449")
    ax.grid(axis="x", color="#d9e0e8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9aa7b5")
    ax.tick_params(axis="y", length=0, pad=9)
    fig.text(0.10, 0.025,
             "Recorded module-boundary medians from profile_20261028.json. Their sum is approximate; this is not an end-to-end benchmark.",
             fontsize=9, color="#526174")
    fig.subplots_adjust(left=0.20, right=0.96, top=0.82, bottom=0.18)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("svg", "png"):
        fig.savefig(args.output.with_suffix(f".{suffix}"), bbox_inches="tight", facecolor="white",
                    dpi=220 if suffix == "png" else None)
    plt.close(fig)
    print(f"Wrote {args.output.with_suffix('.png')} and {args.output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
