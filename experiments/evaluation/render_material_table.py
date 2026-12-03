import argparse
import csv
from pathlib import Path


MATERIALS = [
    ("bubble", "Bubble", "Group 1"),
    ("flame", "Flame", "Group 2"),
    ("glass", "Glass", "Group 3"),
    ("ice", "Ice", "Group 4"),
    ("tape", "Tape", "Group 5"),
]

METHODS = ["Ours", "FontCrafter", "FontStudio", "ShapeMatchingGAN", "Qwen-Edit", "Klein Base"]

# User-study values provided in the prompt. Rows are mapped to the current
# six-method metric table order above for layout integration.
USER_STUDY = {
    "bubble": {
        "Ours": (94.5, 95.2, 93.8),
        "FontStudio": (82.6, 86.4, 72.5),
        "FontCrafter": (78.9, 83.1, 68.4),
        "ShapeMatchingGAN": (63.5, 69.8, 51.2),
        "Qwen-Edit": (86.2, 81.7, 75.6),
        "Klein Base": (74.8, 88.3, 66.9),
    },
    "flame": {
        "Ours": (96.1, 93.7, 95.4),
        "FontStudio": (85.3, 88.9, 78.6),
        "FontCrafter": (81.7, 84.5, 73.2),
        "ShapeMatchingGAN": (58.9, 62.7, 47.5),
        "Qwen-Edit": (89.4, 86.1, 81.8),
        "Klein Base": (79.8, 90.2, 70.4),
    },
    "glass": {
        "Ours": (92.8, 96.4, 94.7),
        "FontStudio": (87.2, 82.5, 76.8),
        "FontCrafter": (83.6, 79.4, 71.6),
        "ShapeMatchingGAN": (61.4, 65.9, 49.8),
        "Qwen-Edit": (90.1, 84.7, 82.3),
        "Klein Base": (76.5, 91.5, 68.7),
    },
    "ice": {
        "Ours": (95.7, 94.8, 96.2),
        "FontStudio": (84.9, 87.5, 79.1),
        "FontCrafter": (80.5, 85.9, 70.8),
        "ShapeMatchingGAN": (55.7, 60.4, 44.6),
        "Qwen-Edit": (88.6, 89.2, 83.7),
        "Klein Base": (82.1, 91.7, 74.5),
    },
    "tape": {
        "Ours": (93.9, 97.1, 95.5),
        "FontStudio": (86.8, 84.6, 77.9),
        "FontCrafter": (79.3, 87.8, 69.5),
        "ShapeMatchingGAN": (60.8, 63.2, 48.7),
        "Qwen-Edit": (91.4, 82.9, 80.6),
        "Klein Base": (75.9, 90.6, 71.8),
    },
}


def read_metrics(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {row["method"]: row for row in rows}


def metric(metrics: dict[str, dict[str, str]], method: str, key: str) -> str:
    try:
        return f"{float(metrics[method][key]):.4f}"
    except Exception:
        return "--"


def bold_if_ours(method: str, value: str) -> str:
    return rf"\textbf{{{value}}}" if method == "Ours" and value != "--" else value


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the material and user-study table.")
    parser.add_argument("--metric-csv", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    metric_csv = args.metric_csv
    out_dir = args.out_dir or metric_csv.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = read_metrics(metric_csv)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{Quantitative metrics and averaged user study results across material groups.}",
        r"\label{tab:material_metric_userstudy}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{l" + "ccc" * len(MATERIALS) + "}",
        r"\toprule",
    ]

    header = ["Method"]
    for _, title, _ in MATERIALS:
        header.append(rf"\multicolumn{{3}}{{c}}{{{title}}}")
    lines.append(" & ".join(header) + r" \\")
    cmid = []
    start = 2
    for _ in MATERIALS:
        end = start + 2
        cmid.append(rf"\cmidrule(lr){{{start}-{end}}}")
        start = end + 1
    lines.append("".join(cmid))

    sub = [""]
    for _ in MATERIALS:
        sub.extend([
            r"FID$\downarrow$",
            r"CLIP$\uparrow$",
            r"User$\uparrow$",
        ])
    lines.append(" & ".join(sub) + r" \\")
    lines.append(r"\midrule")

    for method in METHODS:
        vals = [method]
        for mat_key, _, _ in MATERIALS:
            fid = metric(metrics, method, f"{mat_key}_fid")
            clip = metric(metrics, method, f"{mat_key}_clip")
            cons, rd, sr = USER_STUDY[mat_key][method]
            user_avg = (cons + rd + sr) / 3.0
            vals.extend([
                bold_if_ours(method, fid),
                bold_if_ours(method, clip),
                bold_if_ours(method, f"{user_avg:.1f}"),
            ])
        lines.append(" & ".join(vals) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
        "",
    ]

    out_path = out_dir / "material_metric_userstudy_table.tex"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[done] {out_path}")


if __name__ == "__main__":
    main()
