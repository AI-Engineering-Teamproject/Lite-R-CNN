from __future__ import annotations
import argparse
from pathlib import Path
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

LAYERS = [
    (0, "Stem 3 -> 16", "3x3 / s2", 16, 2, "Hardswish | no SE"),
    (1, "IR 16 -> 16 -> 16", "3x3 / s1", 16, 2, "ReLU | no SE"),
    (2, "IR 16 -> 64 -> 24", "3x3 / s2", 24, 4, "ReLU | no SE"),
    (3, "IR 24 -> 72 -> 24", "3x3 / s1", 24, 4, "ReLU | no SE"),
    (4, "IR 24 -> 72 -> 40", "5x5 / s2", 40, 8, "ReLU | SE"),
    (5, "IR 40 -> 120 -> 40", "5x5 / s1", 40, 8, "ReLU | SE"),
    (6, "IR 40 -> 120 -> 40", "5x5 / s1", 40, 8, "ReLU | SE"),
    (7, "IR 40 -> 240 -> 80", "3x3 / s2", 80, 16, "Hardswish | no SE"),
    (8, "IR 80 -> 200 -> 80", "3x3 / s1", 80, 16, "Hardswish | no SE"),
    (9, "IR 80 -> 184 -> 80", "3x3 / s1", 80, 16, "Hardswish | no SE"),
    (10, "IR 80 -> 184 -> 80", "3x3 / s1", 80, 16, "Hardswish | no SE"),
    (11, "IR 80 -> 480 -> 112", "3x3 / s1", 112, 16, "Hardswish | SE"),
    (12, "IR 112 -> 672 -> 112", "3x3 / s1", 112, 16, "Hardswish | SE"),
    (13, "IR 112 -> 672 -> 160", "5x5 / s2", 160, 32, "Hardswish | SE"),
    (14, "IR 160 -> 960 -> 160", "5x5 / s1", 160, 32, "Hardswish | SE"),
    (15, "IR 160 -> 960 -> 160", "5x5 / s1", 160, 32, "Hardswish | SE"),
    (16, "Final Conv 160 -> 960", "1x1 / s1", 960, 32, "Hardswish | no SE"),
]

COLORS = {
    "navy": "#1f3552", "blue": "#3b6fb6", "teal": "#167d72",
    "pale": "#f2f5f9", "line": "#cbd5e1", "ink": "#1c2735",
    "muted": "#5d6b7c", "green": "#e6f5ef", "bluebg": "#eaf1fb",
    "orange": "#c07822", "orangebg": "#fff3e3", "purple": "#7653a6",
}

def save_figure(fig, outdir: Path, stem: str):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(outdir / f"{stem}.{ext}", bbox_inches="tight", facecolor="white",
                    dpi=220 if ext == "png" else None)
    plt.close(fig)

def draw_backbone(version: str, outdir: Path, taps: dict):
    fig, ax = plt.subplots(figsize=(16, 11.4))
    fig.subplots_adjust(left=0.02, right=0.985, top=0.91, bottom=0.06)
    ax.set_xlim(0, 1.12)
    ax.set_ylim(-0.35, 19.2)
    ax.axis("off")
    fig.suptitle(f"MobileNetV3-Large layer map | Lite R-CNN {version}",
                 fontsize=21, fontweight="bold", color=COLORS["navy"], y=0.98)
    ax.text(0.01, 18.25, "features", fontsize=10, fontweight="bold", color=COLORS["muted"])
    ax.text(0.09, 18.25, "block and channel flow", fontsize=10, fontweight="bold", color=COLORS["muted"])
    ax.text(0.40, 18.25, "spatial kernel / layer stride", fontsize=9, fontweight="bold", color=COLORS["muted"])
    ax.text(0.59, 18.25, "output channels", fontsize=9, fontweight="bold", color=COLORS["muted"])
    ax.text(0.81, 18.25, "cumulative stride", fontsize=9, fontweight="bold", color=COLORS["muted"])
    ax.text(0.93, 18.25, "activation / SE", fontsize=9, fontweight="bold", color=COLORS["muted"])
    ax.text(1.075, 18.25, "project tap", fontsize=9, fontweight="bold", color=COLORS["muted"], ha="center")
    tap_indices = set(taps)
    for row, (idx, block, kernel, outch, cumulative, act) in enumerate(LAYERS):
        y = 17.35 - row
        selected = idx in tap_indices
        bg = COLORS["bluebg"] if selected and version == "v2" else (COLORS["green"] if selected else "#ffffff")
        edge = COLORS["blue"] if selected and version == "v2" else (COLORS["teal"] if selected else "#e4e9ef")
        row_fill = "#f5f8fb" if row % 2 else "#ffffff"
        row_edge = "#d3dce6"
        ax.add_patch(FancyBboxPatch((0.005, y-0.38), 1.10, 0.76,
                    boxstyle="round,pad=0.008,rounding_size=0.035",
                    facecolor=bg if selected else row_fill,
                    edgecolor=edge if selected else row_edge,
                    linewidth=1.2 if selected else 0.7))
        ax.text(0.025, y, f"{idx:02d}", va="center", fontsize=9, color=COLORS["ink"], fontweight="bold" if selected else "normal")
        ax.text(0.09, y, block, va="center", fontsize=9, color=COLORS["ink"])
        ax.text(0.405, y, kernel, va="center", fontsize=8.5, color=COLORS["ink"])
        ax.add_patch(Rectangle((0.585, y-0.10), 0.13, 0.20, facecolor="#dce4ed", edgecolor="none"))
        ax.add_patch(Rectangle((0.585, y-0.10), 0.13*outch/960, 0.20, facecolor=COLORS["blue"] if selected else "#7188a3", edgecolor="none"))
        ax.text(0.735, y, f"{outch}", va="center", fontsize=9, color=COLORS["ink"])
        ax.text(0.825, y, f"/{cumulative}", va="center", fontsize=9, color=COLORS["ink"])
        ax.text(0.93, y, act, va="center", fontsize=8.1, color=COLORS["ink"])
        tag = taps.get(idx, "")
        if version == "v2" and idx == 3:
            tag = "C2 omitted"
        ax.text(1.075, y, tag, va="center", ha="center", fontsize=8,
                color=COLORS["teal"] if selected else COLORS["muted"],
                fontweight="bold" if selected else "normal")
    ax.text(0.01, -0.08,
            "IR flow: expansion 1x1 (when present) -> depthwise convolution -> optional SE -> projection 1x1. "
            "Local stride differs from cumulative output stride.",
            fontsize=9, color=COLORS["muted"])
    name = f"lite_rcnn_{version}_backbone_layer_map"
    save_figure(fig, outdir, name)

def draw_anchor_chart(version: str, cfg_path: Path, outdir: Path):
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    model = cfg["model"]
    image_size = int(cfg["image_size"])
    sizes = model["rpn_anchor_sizes"]
    strides = [8,16,32] if version == "v2" else [4,8,16,32,64,128]
    levels = ["P3","P4","P5"] if version == "v2" else ["P2","P3","P4","P5","P6","P7"]
    ratios = (0.5,1.0,2.0)
    rows=[]
    for level,stride,scales in zip(levels,strides,sizes):
        side = image_size // stride
        loc = side*side
        per_loc = len(scales)*len(ratios)
        count = loc*per_loc
        rows.append((level,stride,side,scales,per_loc,count))
    total=sum(r[-1] for r in rows)
    fig,ax=plt.subplots(figsize=(14, 3.5+len(rows)*0.82))
    fig.subplots_adjust(left=0.32,right=0.96,top=0.86,bottom=0.28)
    fig.suptitle(f"RPN feature levels and anchor counts | Lite R-CNN {version}",
                 fontsize=19,fontweight="bold",color=COLORS["navy"],y=0.97)
    labels=[f"{l} | stride {s} | map {n}x{n}\nsizes {', '.join(map(str,sc))} px | {per} anchors/location"
            for l,s,n,sc,per,c in rows]
    vals=[r[-1] for r in rows]
    y=list(range(len(rows)))
    colors=[COLORS["orange"] if version=="v3" and r[0]=="P2" else COLORS["blue"] for r in rows]
    ax.barh(y,vals,height=0.58,color=colors,edgecolor="white",linewidth=0.8)
    ax.set_yticks(y,labels,fontsize=9.5)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.invert_yaxis()
    xmax=max(vals)*1.32
    ax.set_xlim(0,xmax)
    ax.set_xlabel("Generated location-anchor combinations before proposal top-k and NMS",fontsize=11)
    ax.grid(axis="x",color="#d9e0e8",linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9aa7b5")
    for i,value in enumerate(vals):
        ax.text(value+xmax*0.012,i,f"{value:,}",va="center",fontsize=9,fontweight="bold",color=COLORS["ink"])
    fig.text(0.30,0.135,f"Total per image: {total:,} anchors | aspect ratios at each level: 0.5, 1.0, 2.0",
             fontsize=10.5,fontweight="bold",color=COLORS["navy"])
    fig.text(0.30,0.085,"For a nominal 640x640 square input; actual feature-map sizes vary with image aspect ratio.",
             fontsize=9,color=COLORS["muted"])
    fig.text(0.30,0.040,"Generated anchors only; inference caps: pre-NMS 1,000/level, post-NMS 300/image.",
             fontsize=9,color=COLORS["muted"])
    name=f"lite_rcnn_{version}_anchor_levels"
    save_figure(fig,outdir,name)

def draw_box(ax,xy,w,h,title,detail,face,edge,color=COLORS["ink"],fs=10):
    x,y=xy
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.05,rounding_size=0.10",
                facecolor=face,edgecolor=edge,linewidth=1.6))
    ax.text(x+w/2,y+h*0.63,title,ha="center",va="center",fontsize=fs,fontweight="bold",color=color)
    ax.text(x+w/2,y+h*0.31,detail,ha="center",va="center",fontsize=fs-1,color=COLORS["ink"])

def route_arrow(ax, points, color="#53657d", lw=1.55, ls="-", mutation=10):
    """Draw an orthogonal connector whose arrowhead stops short of its target box."""
    for start, end in zip(points, points[1:]):
        final = end == points[-1]
        if final:
            ax.add_patch(FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=mutation,
                linewidth=lw, color=color, linestyle=ls,
                shrinkA=0, shrinkB=7, connectionstyle="arc3,rad=0",
            ))
        else:
            ax.plot((start[0], end[0]), (start[1], end[1]),
                    color=color, linewidth=lw, linestyle=ls,
                    solid_capstyle="round", zorder=1)

def draw_kd(outdir: Path):
    fig, ax = plt.subplots(figsize=(16, 8.8))
    fig.subplots_adjust(left=0.035, right=0.985, top=0.90, bottom=0.08)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    fig.suptitle("Lite R-CNN v3 knowledge distillation | training-only paths",
                 fontsize=20, fontweight="bold", color=COLORS["navy"], y=0.975)
    ax.text(8.0, 8.43,
            "Slate: student forward  |  Orange: frozen teacher  |  Dashed blue: shared sampled student RoIs",
            ha="center", fontsize=9, color=COLORS["muted"])
    ax.text(2.65, 5.86, "DISTILLATION LOSSES", fontsize=9.5, fontweight="bold", color=COLORS["purple"])

    student = [
        ((0.35, 7.20), 1.55, 0.90, "Input image", "transformed tensor", COLORS["bluebg"], COLORS["blue"], COLORS["ink"], 8.5),
        ((2.10, 7.20), 1.95, 0.90, "MobileNetV3-Large", "C2-C5 feature taps", COLORS["bluebg"], COLORS["blue"], COLORS["ink"], 9),
        ((4.25, 7.20), 1.90, 0.90, "Lite FPN", "P2-P5: 64 ch", COLORS["bluebg"], COLORS["blue"], COLORS["ink"], 9),
        ((6.35, 7.20), 1.55, 0.90, "Student RPN", "proposals + obj/box loss", COLORS["bluebg"], COLORS["blue"], COLORS["ink"], 8),
        ((8.10, 7.20), 1.85, 0.90, "Proposal sampling", "select_training_samples", "#eaf1fb", COLORS["blue"], COLORS["ink"], 8),
        ((10.15, 7.20), 1.90, 0.90, "Student RoI head", "RoIAlign + box head", COLORS["bluebg"], COLORS["blue"], COLORS["ink"], 8.5),
        ((12.25, 7.20), 2.10, 0.90, "Student outputs", "class logits + box deltas", COLORS["green"], COLORS["teal"], COLORS["ink"], 8.5),
    ]
    teacher = [
        ((0.35, 0.95), 1.55, 0.90, "Same input", "student-transformed tensor", "#fff5e8", COLORS["orange"], COLORS["ink"], 8),
        ((2.10, 0.95), 2.00, 0.90, "Frozen Faster R-CNN", "ResNet50-FPN | eval / no grad\nRPN skipped", "#fff5e8", COLORS["orange"], COLORS["ink"], 7.8),
        ((4.30, 0.95), 1.85, 0.90, "Teacher FPN maps", "P2-P5 | 256 ch", "#fff5e8", COLORS["orange"], COLORS["ink"], 8.5),
        ((8.25, 0.95), 1.95, 0.90, "Teacher RoI head", "same sampled student RoIs", "#fff5e8", COLORS["orange"], COLORS["ink"], 7.8),
        ((10.40, 0.95), 2.00, 0.90, "Teacher logits", "class scores", "#fff5e8", COLORS["orange"], COLORS["ink"], 8.5),
    ]

    # The two KD terms are placed directly below their student/teacher sources.
    draw_box(ax, (2.65, 4.55), 3.25, 1.02, "Feature distillation",
             "P2-P5 | 64->256 adapters\nnormalized Smooth L1 | weight 0.5",
             "#f7f1fc", COLORS["purple"], fs=9)
    draw_box(ax, (10.20, 4.55), 3.60, 1.02, "RoI-logit distillation",
             "same sampled RoIs | KL, T=2, x4\nweight 1.0",
             "#f7f1fc", COLORS["purple"], fs=9)

    # Student forward arrows are short, horizontal, and do not cross other blocks.
    student_edges = [(1.90, 2.10), (4.05, 4.25), (6.15, 6.35),
                     (7.90, 8.10), (9.95, 10.15), (12.05, 12.25)]
    for x1, x2 in student_edges:
        route_arrow(ax, [(x1, 7.65), (x2, 7.65)], color="#53657d", lw=1.55, mutation=9)

    # The frozen teacher reuses the student's transformed tensor and skips its RPN.
    for x1, x2 in [(1.90, 2.10), (4.10, 4.30), (6.15, 8.25), (10.20, 10.40)]:
        route_arrow(ax, [(x1, 1.40), (x2, 1.40)], color=COLORS["orange"], lw=1.5, mutation=9)
    route_arrow(ax, [(1.12, 7.20), (1.12, 1.85)], color=COLORS["orange"], ls="--", lw=1.45, mutation=9)
    ax.text(1.28, 4.50, "same tensor", fontsize=8, color=COLORS["orange"], rotation=90,
            ha="left", va="center", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})

    # Matched student/teacher feature maps feed the feature loss from opposite sides.
    route_arrow(ax, [(5.20, 7.20), (5.20, 5.57)], color=COLORS["blue"], lw=1.5, mutation=9)
    route_arrow(ax, [(5.20, 1.85), (5.20, 4.55)], color=COLORS["orange"], lw=1.5, mutation=9)

    # Student and teacher class logits for the same RoIs feed the KL loss.
    route_arrow(ax, [(13.30, 7.20), (13.30, 5.57)], color=COLORS["blue"], lw=1.5, mutation=9)
    route_arrow(ax, [(11.40, 1.85), (11.40, 4.55)], color=COLORS["orange"], lw=1.5, mutation=9)

    # The sampler's output also reaches the teacher RoI head. This route uses the
    # open gap between the loss boxes and the teacher feature/head blocks.
    route_arrow(ax, [(9.95, 7.65), (9.95, 2.30), (9.225, 2.30), (9.225, 1.85)],
                color=COLORS["blue"], ls="--", lw=1.5, mutation=9)
    ax.text(10.10, 2.45, "shared RoIs", fontsize=8, color=COLORS["blue"],
            ha="left", va="bottom", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})

    for box in student + teacher:
        draw_box(ax, *box)
    ax.text(8.0, 0.58,
            "TRAINING OBJECTIVE: L_RPN + L_RoI + 0.5 L_feature + 1.0 L_KL",
            ha="center", fontsize=9.5, fontweight="bold", color=COLORS["ink"])
    ax.text(8.0, 0.34,
            "RoI KL uses T=2 and includes the implementation's T^2=4 multiplier.",
            ha="center", fontsize=8.5, color=COLORS["muted"])
    ax.text(8.0, 0.12,
            "At inference, teacher and KD branches are absent; the trained student detector runs alone.",
            ha="center", fontsize=8.5, fontweight="bold", color=COLORS["muted"])
    save_figure(fig, outdir, "lite_rcnn_v3_distillation_flow")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--project-root",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    root=a.project_root
    draw_backbone("v2",a.output_dir,{6:"C3 | s8",12:"C4 | s16",16:"C5 | s32"})
    draw_backbone("v3",a.output_dir,{3:"C2 | s4",6:"C3 | s8",12:"C4 | s16",16:"C5 | s32"})
    draw_anchor_chart("v2",root/"configs"/"coco.yaml",a.output_dir)
    draw_anchor_chart("v3",root/"configs"/"coco_v3.yaml",a.output_dir)
    draw_kd(a.output_dir)

if __name__=="__main__":
    main()
