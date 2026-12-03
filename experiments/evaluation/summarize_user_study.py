import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


METRICS = [
    ("best_material_fidelity_A_B_C_D", "Material Fidelity"),
    ("best_shape_readability_A_B_C_D", "Shape Readability"),
    ("best_compositing_quality_A_B_C_D", "Compositing Quality"),
    ("overall_best_A_B_C_D", "Overall Preference"),
]
METHODS = ["Ours", "FontCrafter", "FontStudio", "ShapeMatchingGAN"]


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_key(rows: list[dict]) -> dict[tuple[str, str], str]:
    key = {}
    for row in rows:
        trial = row.get("trial", "").strip()
        option = row.get("option", "").strip().upper()
        method = row.get("method", "").strip()
        if trial and option and method:
            key[(trial, option)] = method
    return key


def pct(wins: int, total: int) -> float:
    return 100.0 * wins / total if total else 0.0


def summarize(choice_rows: list[dict], answer_key: dict[tuple[str, str], str]):
    total_rows = []
    material_rows = []

    for col, label in METRICS:
        counts = Counter()
        total = 0
        for row in choice_rows:
            trial = row.get("trial", "").strip()
            option = row.get(col, "").strip().upper()
            method = answer_key.get((trial, option))
            if method:
                counts[method] += 1
                total += 1
        for method in METHODS:
            total_rows.append(
                {
                    "metric": label,
                    "method": method,
                    "wins": counts[method],
                    "total": total,
                    "percent": f"{pct(counts[method], total):.2f}",
                }
            )

    material_set = sorted({row.get("material", "").strip() for row in choice_rows if row.get("material", "").strip()})
    for material in material_set:
        for col, label in METRICS:
            counts = Counter()
            total = 0
            for row in choice_rows:
                if row.get("material", "").strip() != material:
                    continue
                trial = row.get("trial", "").strip()
                option = row.get(col, "").strip().upper()
                method = answer_key.get((trial, option))
                if method:
                    counts[method] += 1
                    total += 1
            for method in METHODS:
                material_rows.append(
                    {
                        "material": material,
                        "metric": label,
                        "method": method,
                        "wins": counts[method],
                        "total": total,
                        "percent": f"{pct(counts[method], total):.2f}",
                    }
                )

    return total_rows, material_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_latex(path: Path, total_rows: list[dict]) -> None:
    by_metric = defaultdict(dict)
    for row in total_rows:
        by_metric[row["metric"]][row["method"]] = row

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{User study preference rates. Participants select the best result among four anonymized candidates for each criterion.}",
        r"\label{tab:user_study}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Criterion & Ours & FontCrafter & FontStudio & ShapeMatchingGAN \\",
        r"\midrule",
    ]
    for _, label in METRICS:
        values = []
        metric_rows = by_metric[label]
        best = max(float(metric_rows[m]["percent"]) for m in METHODS)
        for method in METHODS:
            value = float(metric_rows[method]["percent"])
            text = f"{value:.1f}\\%"
            if abs(value - best) < 1e-8:
                text = r"\textbf{" + text + "}"
            values.append(text)
        lines.append(f"{label} & " + " & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2] / "outputs/user_study_formal"))
    args = parser.parse_args()

    root = Path(args.root)
    answer_key = build_key(read_csv(root / "answer_key.csv"))
    choice_rows = read_csv(root / "choice_template.csv")
    total_rows, material_rows = summarize(choice_rows, answer_key)
    write_csv(root / "user_study_choice_summary.csv", total_rows)
    write_csv(root / "user_study_choice_by_material.csv", material_rows)
    write_latex(root / "user_study_table.tex", total_rows)

    print("[summary]")
    for _, label in METRICS:
        subset = [r for r in total_rows if r["metric"] == label]
        print(label)
        for row in subset:
            print(f"  {row['method']}: {row['wins']}/{row['total']} ({row['percent']}%)")
    print(f"[done] {root / 'user_study_choice_summary.csv'}")
    print(f"[done] {root / 'user_study_choice_by_material.csv'}")
    print(f"[done] {root / 'user_study_table.tex'}")


if __name__ == "__main__":
    main()
