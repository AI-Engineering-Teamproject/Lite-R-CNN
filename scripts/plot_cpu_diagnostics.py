"""Create focused supplementary CPU figures from recorded evaluation artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/evaluation_runs/20261101_054559"
EVAL = RUN / "evaluation.json"
OUT = RUN
MODELS = ("Faster R-CNN", "Lite R-CNN v2", "Lite R-CNN v3")
COLORS = ("#386CB0", "#E68632", "#3C9D75")
TEXT = "#263445"
GRID = "#DCE3EA"


def load_records() -> tuple[dict, list[dict]]:
    payload = json.loads(EVAL.read_text(encoding="utf-8"))
    metadata, rows = payload["metadata"], payload["results"]
    if metadata.get("device") != "cpu" or metadata.get("images_evaluated") != 1000:
        raise ValueError("Expected the recorded CPU evaluation on the shared 1,000-image subset")
    if tuple(row["model"] for row in rows) != MODELS:
        raise ValueError("Unexpected model names/order in evaluation.json")
    if any(row.get("device") != "cpu" or row.get("images_evaluated") != 1000 for row in rows):
        raise ValueError("All rows must be CPU results for 1,000 images")
    return metadata, rows


def finish(fig: plt.Figure, stem: str, note: str | None = None) -> None:
    if note:
        fig.text(0.5, 0.025, note, ha="center", va="bottom", fontsize=8.5, color="#596779")
    fig.savefig(OUT / f"{stem}.png", dpi=240, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT / (stem + '.png')} and .svg")


def style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color("#AAB4C0")
    ax.spines["bottom"].set_color("#AAB4C0")
    ax.tick_params(length=0, colors=TEXT, labelsize=10)


def grouped_bars(ax: plt.Axes, categories: list[str], values_by_model: list[list[float]],
                 ylabel: str, title: str, *, ymax: float = 100) -> None:
    x = np.arange(len(categories))
    width = 0.22
    for i, (name, color) in enumerate(zip(MODELS, COLORS)):
        values = np.asarray(values_by_model[i]) * 100
        bars = ax.bar(x + (i - 1) * width, values, width, color=color, label=name,
                      edgecolor="white", linewidth=0.7)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8, color=TEXT)
    ax.set_xticks(x, categories)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=TEXT, pad=10)
    ax.set_ylim(0, ymax)
    style_axis(ax)


def plot_object_scale(rows: list[dict], meta: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4))
    fig.suptitle("CPU accuracy and recall profiles", y=0.98, fontsize=17, fontweight="bold", color=TEXT)
    fig.text(0.5, 0.85,
             f"COCO val2017 shared subset: 1,000 images (seed {meta['seed']})  |  640 px  |  batch 1  |  FP32",
             ha="center", fontsize=10, color="#596779")
    grouped_bars(axes[0], ["Small", "Medium", "Large"],
                 [[r["AP_S"], r["AP_M"], r["AP_L"]] for r in rows],
                 "Average precision (%)", "AP by object size")
    grouped_bars(axes[1], ["Small", "Medium", "Large"],
                 [[r["AR_S"], r["AR_M"], r["AR_L"]] for r in rows],
                 "Average recall (%)", "AR by object size")
    grouped_bars(axes[2], ["AR@1", "AR@10", "AR@100"],
                 [[r["AR@1"], r["AR@10"], r["AR@100"]] for r in rows],
                 "Average recall (%)", "AR by maximum detections")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=3,
               loc="lower center", bbox_to_anchor=(0.5, 0.085), fontsize=9)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.75, bottom=0.20, wspace=0.25)
    finish(fig, "cpu_object_scale_metrics",
           "AP and AR use COCO evaluation; size ranges follow COCO area categories (S/M/L).")


def plot_recall_diagnostics(rows: list[dict], meta: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.7))
    fig.suptitle("CPU precision and proposal recall diagnostics", y=0.98, fontsize=17, fontweight="bold", color=TEXT)
    fig.text(0.5, 0.85,
             f"COCO val2017 shared subset: 1,000 images (seed {meta['seed']})  |  640 px  |  batch 1  |  FP32",
             ha="center", fontsize=10, color="#596779")

    ax = axes[0]
    x = np.arange(2)
    width = 0.22
    for i, (row, color) in enumerate(zip(rows, COLORS)):
        vals = [row["Precision_IoU50_score0.5"] * 100, row["Recall_IoU50_score0.5"] * 100]
        bars = ax.bar(x + (i - 1) * width, vals, width, color=color, label=MODELS[i],
                      edgecolor="white", linewidth=0.7)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8, color=TEXT)
    ax.set_xticks(x, ["Precision", "Recall"])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 82)
    ax.set_title("Final detections at score ≥ 0.50", loc="left", fontsize=13, fontweight="bold", color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style_axis(ax)
    ax.text(0.02, 0.97, "Class-aware greedy matching; IoU ≥ 0.50", transform=ax.transAxes,
            va="top", fontsize=9, color="#596779")

    ax = axes[1]
    series = [
        ("R@100 · IoU 0.50", "proposal_R@100_IoU50", "#4C78A8"),
        ("R@100 · IoU 0.75", "proposal_R@100_IoU75", "#9ECAE9"),
        ("R@300 · IoU 0.50", "proposal_R@300_IoU50", "#F58518"),
        ("R@300 · IoU 0.75", "proposal_R@300_IoU75", "#FFBF79"),
    ]
    x = np.arange(len(rows))
    width = 0.18
    for j, (label, key, color) in enumerate(series):
        vals = [row["proposal_recall"][key.replace("proposal_", "")] * 100 for row in rows]
        bars = ax.bar(x + (j - 1.5) * width, vals, width, label=label, color=color,
                      edgecolor="white", linewidth=0.6)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7, color=TEXT, rotation=90)
    ax.set_xticks(x, MODELS)
    ax.set_ylabel("Proposal recall (%)")
    ax.set_ylim(0, 100)
    ax.set_title("RPN proposals before the RoI head", loc="left", fontsize=13, fontweight="bold", color=TEXT)
    ax.text(0.02, 0.97, "Mean over 986 images containing ground-truth boxes", transform=ax.transAxes,
            va="top", fontsize=9, color="#596779")
    style_axis(ax)
    recall_handles, recall_labels = ax.get_legend_handles_labels()
    fig.legend(recall_handles, recall_labels, frameon=False, fontsize=8, ncols=4,
               loc="lower center", bbox_to_anchor=(0.5, 0.105))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.75, bottom=0.25, wspace=0.18)
    finish(fig, "cpu_recall_diagnostics",
           "P/R: score ≥ 0.50 and class-aware IoU ≥ 0.50. Proposal recall: top 100/300 returned RPN boxes; it is not final-detection recall.")


def plot_runtime_diagnostics(rows: list[dict], meta: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.0))
    fig.suptitle("CPU inference timing details", y=0.98, fontsize=17, fontweight="bold", color=TEXT)
    fig.text(0.5, 0.85,
             f"640 px  |  batch 1  |  FP32  |  stage profiles: {max(3, 5)} repeated forward passes",
             ha="center", fontsize=10, color="#596779")

    ax = axes[0]
    keys = ["backbone_latency_ms", "bifpn_latency_ms", "rpn_latency_ms", "roi_head_latency_ms"]
    labels = ["Backbone", "BiFPN / neck", "RPN", "RoI heads"]
    x = np.arange(len(keys))
    width = 0.21
    for i, (row, color) in enumerate(zip(rows, COLORS)):
        for j, key in enumerate(keys):
            val = row.get(key)
            xpos = x[j] + (i - 1) * width
            if val is None:
                ax.text(xpos, 7, "N/A", ha="center", va="bottom", fontsize=7.5, color="#737F8C")
            else:
                ax.bar(xpos, val, width, color=color, edgecolor="white", linewidth=0.6,
                       label=MODELS[i] if j == 0 else None)
                ax.text(xpos, val * 1.12, f"{val:.0f}", ha="center", va="bottom", fontsize=7, color=TEXT, rotation=90)
    ax.set_xticks(x, labels)
    ax.set_yscale("log")
    ax.set_ylim(5, 3000)
    ax.set_ylabel("Module-hook median (ms, log scale)")
    ax.set_title("Per-module timing probes", loc="left", fontsize=13, fontweight="bold", color=TEXT)
    style_axis(ax)
    ax.legend(frameon=False, fontsize=8, ncols=1, loc="upper right")
    ax.text(0.02, 0.97, "Faster hook includes its FPN; no BiFPN neck", transform=ax.transAxes,
            va="top", fontsize=9, color="#596779")

    ax = axes[1]
    x = np.arange(len(rows))
    width = 0.29
    for i, (key, label, color) in enumerate([
        ("latency_p50_100_proposals_ms", "RPN test cap = 100", "#6A9FD2"),
        ("latency_p50_300_proposals_ms", "RPN test cap = 300", "#E68632"),
    ]):
        vals = [row[key] for row in rows]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, color=color, label=label,
                      edgecolor="white", linewidth=0.7)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val * 1.12, f"{val:.0f}", ha="center",
                    va="bottom", fontsize=8, color=TEXT, rotation=90)
    ax.set_xticks(x, MODELS)
    ax.set_yscale("log")
    ax.set_ylim(100, 6000)
    ax.set_ylabel("Single-image p50 latency (ms, log scale)")
    ax.set_title("Latency when changing the RPN proposal cap", loc="left", fontsize=13, fontweight="bold", color=TEXT)
    style_axis(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.75, bottom=0.20, wspace=0.22)
    finish(fig, "cpu_runtime_diagnostics",
           "Module hooks are separate probes and should not be summed as end-to-end latency. Proposal-cap results report latency only; AP was not recomputed for each cap.")


def plot_storage_compute(rows: list[dict], meta: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6))
    fig.suptitle("CPU model footprint and profiler-counted operations", y=0.98, fontsize=17, fontweight="bold", color=TEXT)
    fig.text(0.5, 0.85,
             f"Same three models as the 1,000-image CPU run  |  input {meta['image_size']} px  |  FP32",
             ha="center", fontsize=10, color="#596779")
    x = np.arange(len(rows))

    ax = axes[0]
    state = [r["model_state_size_MB_fp32"] for r in rows]
    bars = ax.bar(x, state, color=COLORS, width=0.62, edgecolor="white")
    ax.bar_label(bars, labels=[f"{v:.1f} MB" for v in state], padding=4, fontsize=9, color=TEXT)
    ax.set_xticks(x, ["Faster", "Lite v2", "Lite v3"])
    ax.set_ylabel("Estimated parameter storage (MB)")
    ax.set_title("FP32 parameter tensors", loc="left", fontsize=12, fontweight="bold", color=TEXT)
    ax.set_ylim(0, max(state) * 1.24)
    style_axis(ax)

    ax = axes[1]
    checkpoints = [r.get("checkpoint_size_MB") for r in rows]
    for j, (val, color) in enumerate(zip(checkpoints, COLORS)):
        if val is None:
            ax.text(j, 2.0, "Not recorded", ha="center", va="bottom", fontsize=8, color="#737F8C")
        else:
            ax.bar(j, val, color=color, width=0.62, edgecolor="white")
            ax.text(j, val + 1.4, f"{val:.1f} MB", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(x, ["Faster", "Lite v2", "Lite v3"])
    ax.set_ylabel("File size (MB)")
    ax.set_title("Saved checkpoint files", loc="left", fontsize=12, fontweight="bold", color=TEXT)
    ax.set_ylim(0, 62)
    style_axis(ax)

    ax = axes[2]
    flops = [r["FLOPs_G_supported_ops"] for r in rows]
    bars = ax.bar(x, flops, color=COLORS, width=0.62, edgecolor="white")
    ax.bar_label(bars, labels=[f"{v:.2f} G" for v in flops], padding=3, fontsize=8, color=TEXT)
    ax.set_xticks(x, ["Faster", "Lite v2", "Lite v3"])
    ax.set_ylabel("Counted operations (G, log scale)")
    ax.set_title("Profiler-supported ops only", loc="left", fontsize=12, fontweight="bold", color=TEXT)
    ax.set_yscale("log")
    ax.set_ylim(3, 300)
    style_axis(ax)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.75, bottom=0.20, wspace=0.27)
    finish(fig, "cpu_model_storage_compute",
           "FP32 storage = parameter count × 4 bytes; checkpoint file size includes saved training state. Profiler count covers supported Conv2d/MatMul only; ROIAlign, NMS and other ops may be omitted, so it is not total FLOPs.")


def plot_historical_cpu_latency(meta: dict) -> None:
    old_dir = ROOT / "outputs/comparison_runs/cpu_val2017"
    old_files = [old_dir / f"{name}_latency.json" for name in
                 ("faster_rcnn", "lite_rcnn_v2", "lite_rcnn_v3")]
    probe_path = ROOT / "outputs/comparison_runs/cpu_faster_rcnn_probe.json"
    if not all(path.is_file() for path in old_files) or not probe_path.is_file():
        print("Historical CPU latency records incomplete; skipped the separate run-to-run figure")
        return
    old = [json.loads(path.read_text(encoding="utf-8")) for path in old_files]
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    if any(record.get("device") != "cpu" for record in old) or probe.get("device") != "cpu":
        raise ValueError("Historical latency records are expected to be CPU measurements")
    current = json.loads(EVAL.read_text(encoding="utf-8"))["results"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4))
    fig.suptitle("CPU latency records from separate runs", y=0.98, fontsize=17, fontweight="bold", color=TEXT)
    fig.text(0.5, 0.85,
             "640 px  |  batch 1  |  FP32  |  separate runs have different sample sizes and iterations",
             ha="center", fontsize=9.5, color="#596779")
    x = np.arange(3)
    for ax, key, short, ylabel in [
        (axes[0], "latency_p50_ms", "p50_ms", "p50 latency (ms, log scale)"),
        (axes[1], "latency_p95_ms", "p95_ms", "p95 latency (ms, log scale)"),
    ]:
        for i, color in enumerate(COLORS):
            current_key = key
            cur = current[i][current_key]
            previous = old[i][short]
            ax.plot([i - 0.22, i + 0.22], [previous, cur], color=color, alpha=0.6, linewidth=1.5, zorder=1)
            ax.scatter(i - 0.22, previous, marker="s", s=68, color=color, edgecolor="white", linewidth=0.8,
                       label="Earlier: 16 images, 5 warm-up / 30 timed" if i == 0 else None, zorder=3)
            ax.scatter(i + 0.22, cur, marker="o", s=72, color=color, edgecolor="white", linewidth=0.8,
                       label="Eval run: 8 images, 10 warm-up / 100 timed" if i == 0 else None, zorder=3)
            ax.annotate(f"{previous:.0f}", (i - 0.22, previous), xytext=(-8, 7), textcoords="offset points",
                        ha="right", fontsize=7.5, color=TEXT)
            ax.annotate(f"{cur:.0f}", (i + 0.22, cur), xytext=(8, 7), textcoords="offset points",
                        ha="left", fontsize=7.5, color=TEXT)
        probe_value = probe[short]
        ax.scatter(0, probe_value, marker="*", s=160, color="#7A5195", edgecolor="white", linewidth=0.8,
                   label="Faster only: 1 image, 2 warm-up / 10 timed", zorder=4)
        ax.annotate(f"{probe_value:.0f}", (0, probe_value), xytext=(0, -13), textcoords="offset points",
                    ha="center", fontsize=7.5, color="#6B467F")
        ax.set_xticks(x, ["Faster R-CNN", "Lite R-CNN v2", "Lite R-CNN v3"])
        ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{short[:3].upper()} across CPU records", loc="left", fontsize=13, fontweight="bold", color=TEXT)
        style_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncols=3,
               loc="upper center", bbox_to_anchor=(0.5, 0.81))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.70, bottom=0.20, wspace=0.18)
    finish(fig, "cpu_latency_separate_runs",
           "All records: CPU, batch 1, 640 px, FP32; images, warm-ups and iterations differ. The Faster-only star is not a three-model comparison.")


def plot_detection_volume(rows: list[dict], meta: dict) -> None:
    legacy_dir = ROOT / "outputs/comparison_runs/val1000_cpu"
    files = [legacy_dir / name for name in
             ("faster_rcnn.json", "lite_rcnn_v2.json", "lite_rcnn_v3.json")]
    if not all(path.is_file() for path in files):
        print("Legacy detection-count records incomplete; skipped detection-volume figure")
        return
    records = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    if any(record.get("images_evaluated") != 1000 or record.get("evaluation_subset_seed") != meta["seed"]
           for record in records):
        raise ValueError("Legacy detection-volume records do not match the 1,000-image seeded subset")
    for current, legacy in zip(rows, records):
        if not np.isclose(current["AP"], legacy["AP_50_95"], rtol=0, atol=1e-10):
            raise ValueError("Legacy detection counts do not match the canonical evaluation AP")

    names = ["Faster R-CNN", "Lite R-CNN v2", "Lite R-CNN v3"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4))
    fig.suptitle("Model-returned detections on the shared 1,000-image subset", y=0.98,
                 fontsize=16, fontweight="bold", color=TEXT)
    fig.text(0.5, 0.85,
             "Legacy comparison records in outputs/comparison_runs/val1000_cpu  |  seed 42  |  device is not stored in these JSON files",
             ha="center", fontsize=9.5, color="#596779")
    x = np.arange(3)

    ax = axes[0]
    detections = [int(record["detections"]) for record in records]
    bars = ax.bar(x, detections, color=COLORS, width=0.62, edgecolor="white")
    ax.bar_label(bars, labels=[f"{value:,}" for value in detections], padding=4, fontsize=9, color=TEXT)
    ax.set_xticks(x, ["Faster", "Lite v2", "Lite v3"])
    ax.set_ylabel("Detection boxes returned")
    ax.set_title("Total boxes across 1,000 images", loc="left", fontsize=12, fontweight="bold", color=TEXT)
    ax.set_ylim(0, max(detections) * 1.22)
    style_axis(ax)

    ax = axes[1]
    images_with = [int(record["images_with_detections"]) for record in records]
    bars = ax.bar(x, images_with, color=COLORS, width=0.62, edgecolor="white")
    ax.bar_label(bars, labels=[f"{value:,} / 1,000" for value in images_with], padding=4, fontsize=9, color=TEXT)
    ax.set_xticks(x, ["Faster", "Lite v2", "Lite v3"])
    ax.set_ylabel("Images with ≥1 detection")
    ax.set_title("Images receiving any output box", loc="left", fontsize=12, fontweight="bold", color=TEXT)
    ax.set_ylim(0, 1150)
    style_axis(ax)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.75, bottom=0.20, wspace=0.22)
    finish(fig, "cpu_detection_volume",
           "Counts describe boxes returned by each detector, not ground-truth object counts or a measure of accuracy. The source JSONs omit device metadata.")


def plot_raw_overlap_diagnostics(meta: dict) -> None:
    source_dir = ROOT / "outputs/comparison_runs/val1000_cpu"
    files = [source_dir / name for name in
             ("faster_rcnn.json", "lite_rcnn_v2.json", "lite_rcnn_v3.json")]
    if not all(path.is_file() for path in files):
        print("Legacy overlap diagnostics incomplete; skipped raw-overlap figure")
        return
    records = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    if any(record.get("images_evaluated") != 1000 or record.get("evaluation_subset_seed") != meta["seed"]
           for record in records):
        raise ValueError("Legacy overlap records do not match the 1,000-image seeded subset")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.5))
    fig.suptitle("Raw maximum-overlap diagnostics", y=0.98, fontsize=17, fontweight="bold", color=TEXT)
    fig.text(0.5, 0.85,
             "Legacy 1,000-image records  |  IoU maximum computed over returned boxes for each image",
             ha="center", fontsize=10, color="#596779")
    grouped_bars(axes[0], ["Any class", "Same class"],
                 [[r["mean_best_iou_any_class"], r["mean_best_iou_same_class"]] for r in records],
                 "Mean per-image maximum IoU (%)", "Mean best overlap per image", ymax=100)
    grouped_bars(axes[1], ["Any class", "Same class"],
                 [[r["images_with_iou50_any_class"] / 1000, r["images_with_iou50_same_class"] / 1000]
                  for r in records],
                 "Images (%)", "Images whose maximum IoU reaches 0.50", ymax=100)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=3,
               loc="lower center", bbox_to_anchor=(0.5, 0.085), fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.75, bottom=0.20, wspace=0.20)
    finish(fig, "cpu_raw_overlap_diagnostics",
           "These legacy diagnostics use the maximum overlap over all returned detections, without an extra score cutoff; they are candidate-count-sensitive and are not COCO AP/recall. Device metadata is absent from the source JSONs.")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta, rows = load_records()
    plot_object_scale(rows, meta)
    plot_recall_diagnostics(rows, meta)
    plot_runtime_diagnostics(rows, meta)
    plot_storage_compute(rows, meta)
    plot_historical_cpu_latency(meta)
    plot_detection_volume(rows, meta)
    plot_raw_overlap_diagnostics(meta)


if __name__ == "__main__":
    main()
