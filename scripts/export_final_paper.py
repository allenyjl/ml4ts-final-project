#!/usr/bin/env python3
"""Build the final paper from frozen analysis outputs, embedding the code archive and checking prose numbers."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlsplit
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs/analysis_complete"
CODE_ZIP = ROOT / "output/Liu_Allen_FinalCode.zip"
MODELS = {
    "recent_average": "Three-game average",
    "ridge_player": "Player",
    "ridge_player_qb": "Player + passing",
    "ridge_player_sack": "Player + sack rate",
    "ridge_player_qb_sack": "Player + both",
}
POSITIONS = ("RB", "WR", "TE")
METHODS = ("three_week_blocks", "game", "team_game")


def read_rows(name):
    with (ANALYSIS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def table(path, align, header, rows):
    def line(cells):
        return " & ".join(cells) + r" \\"
    path.write_text("\n".join([
        rf"\begin{{tabular}}{{{align}}}", r"\toprule", line(header), r"\midrule",
        *(line(row) for row in rows), r"\bottomrule", r"\end{tabular}", "",
    ]))


def write_tables(work, metrics, intervals):
    periods = ("2023", "2024", "2025", "pooled")
    labels = ("2023", "2024", "2025", "2024--25")
    counts = [int(metrics[period, "ALL", "ridge_player"]["n"]) for period in periods]
    table(work / "overall_table.tex", "lrrrr",
          ["Model", *[f"{label} ({n:,})" for label, n in zip(labels, counts)]],
          [[label, *[f"{float(metrics[period, 'ALL', model]['mae']):.4f}" for period in periods]]
           for model, label in MODELS.items()])
    rows = []
    for period, label in zip(periods, (*labels[:3], "Pooled")):
        for pos in POSITIONS:
            n = int(metrics[period, pos, "ridge_player"]["n"])
            maes = [f"{float(metrics[period, pos, model]['mae']):.3f}" for model in MODELS]
            rows.append([label, pos, f"{n:,}", *maes])
    table(work / "position_mae.tex", "llrrrrrr",
          ["Season", "Pos.", "Cases", "Recent", "Player", "+ Pass", "+ Sacks", "+ Both"], rows)

    coverage = {(r["dimension"], r["band"], r["position"]): r for r in read_rows("coverage.csv")}
    rows = []
    for dimension, label, bands in [
        ("recent_ppr", "PPR", [("<5", "$<5$"), ("5–<10", "$5$ to $<10$"), ("10+", r"$\geq 10$")]),
        ("recent_opportunities", "Usage", [("<3", "$<3$"), ("3–<8", "$3$ to $<8$"), ("8+", r"$\geq 8$")]),
    ]:
        for band, display in [*bands, ("unknown history", "unknown history")]:
            cases = [coverage[dimension, band, pos] for pos in POSITIONS]
            rows.append([f"{label}, {display}", *[f"{int(r['scored']):,} / {int(r['assembled']):,}" for r in cases]])
    table(work / "history_coverage.tex", "lrrr", ["Recent history", *POSITIONS], rows)
    rows = []
    for pos in POSITIONS:
        cases = [r for (dimension, _, position), r in coverage.items()
                 if dimension == "recent_ppr" and position == pos]
        assembled = sum(int(r["assembled"]) for r in cases)
        scored = sum(int(r["scored"]) for r in cases)
        rows.append([pos, f"{assembled:,}", f"{scored:,}", f"{100 * scored / assembled:.1f}" + r"\%"])
    table(work / "position_coverage.tex", "lrrr", ["Position", "Assembled", "Eligible", "Coverage"], rows)

    rows = []
    for reference, candidate, label in [
        ("ridge_player", "ridge_player_qb", "Passing after player"),
        ("ridge_player", "ridge_player_sack", "Sacks after player"),
        ("ridge_player_qb", "ridge_player_qb_sack", "Sacks after passing"),
    ]:
        estimates = [intervals[reference, candidate, method] for method in METHODS]
        bounds = [f"[{float(r['lower']):.5f}, {float(r['upper']):.5f}]" for r in estimates]
        rows.append([label, f"{float(estimates[0]['estimate']):.5f}", *bounds])
    table(work / "interval_table.tex", "@{}lrrrr@{}",
          ["Increment", "Gain", "Week blocks", "Games", "Team-games"], rows)


def draw_figure(work, metrics, intervals):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 9, "mathtext.fontset": "stix"})
    fig, ax = plt.subplots(figsize=(5.5, 2.0), layout="constrained")
    for y, method in zip((5, 4, 3), METHODS):
        row = intervals["ridge_player", "ridge_player_qb", method]
        low, gain, high = (float(row[name]) for name in ("lower", "estimate", "upper"))
        ax.errorbar(gain, y, xerr=[[gain-low], [high-gain]], fmt="o",
                    color="#1D4C6B", capsize=3, markersize=4)
    for y, period in [(1.5, "2024"), (0.5, "2025"), (-0.5, "pooled")]:
        gain = (float(metrics[period, "ALL", "ridge_player"]["mae"])
                - float(metrics[period, "ALL", "ridge_player_qb"]["mae"]))
        ax.plot(gain, y, "D", color="#A24727", markersize=4)
    ax.set_yticks([5, 4, 3, 1.5, 0.5, -0.5],
                  ["Week blocks", "Games", "Team-games", "2024", "2025", "2024–25 pooled"])
    ax.text(0.0005, 5.45, "2023 validation: 95% intervals", fontsize=8, style="italic", va="bottom")
    ax.text(0.0005, 1.95, "Holdout: descriptive point gains", fontsize=8, style="italic", va="bottom")
    ax.set(xlim=(-0.001, 0.029), ylim=(-1, 6.0), xlabel="Reduction in MAE (PPR points)")
    ax.set_xticks([0, 0.005, 0.010, 0.015, 0.020, 0.025])
    ax.axvline(0, color="#626970", linestyle="--", linewidth=0.8)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(work / "validation_intervals.pdf")
    plt.close(fig)


def https_url(value, label):
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username:
        raise SystemExit(f"Provide an HTTPS {label} URL with no embedded credentials.")
    return value


def tex_url(value):
    return re.sub(r"([%#])", r"\\\1", quote(value, safe="%:/?&=+#@.,-_~!$*'();"))


def tex_text(value):
    return value.replace("_", r"\_")


def expected_prose(metrics, intervals):
    """Numbers typed into the abstract, scope box, and results; recomputed from the frozen CSVs."""
    mae = lambda period, model, pos="ALL": float(metrics[period, pos, model]["mae"])
    gain = lambda period, ref, cand, pos="ALL": mae(period, ref, pos) - mae(period, cand, pos)
    coverage = {}
    for r in read_rows("coverage.csv"):
        if r["dimension"] == "recent_ppr":
            s, a = coverage.get(r["position"], (0, 0))
            coverage[r["position"]] = (s + int(r["scored"]), a + int(r["assembled"]))
    primary = intervals["ridge_player", "ridge_player_qb", "three_week_blocks"]
    values = [
        f"{mae('pooled', 'recent_average'):.4f}", f"{mae('pooled', 'ridge_player'):.4f}",
        f"{gain('2023', 'recent_average', 'ridge_player'):.4f}",
        f"{gain('pooled', 'recent_average', 'ridge_player'):.4f}",
        f"{gain('2023', 'ridge_player', 'ridge_player_qb'):.4f}",
        f"{gain('pooled', 'ridge_player', 'ridge_player_qb'):.4f}",
        f"{gain('2024', 'ridge_player', 'ridge_player_qb'):.4f}",
        f"{gain('2025', 'ridge_player', 'ridge_player_qb'):.4f}",
        f"{gain('pooled', 'ridge_player', 'ridge_player_qb', 'WR'):.4f}",
        f"{gain('pooled', 'ridge_player', 'ridge_player_qb', 'RB'):.4f}",
        f"{-gain('pooled', 'ridge_player', 'ridge_player_qb', 'TE'):.4f}",
        f"{-gain('pooled', 'ridge_player', 'ridge_player_sack'):.4f}",
        f"{-gain('pooled', 'ridge_player_qb', 'ridge_player_qb_sack'):.4f}",
        f"[{float(primary['lower']):.5f}, {float(primary['upper']):.5f}]",
        *[f"{100 * s / a:.1f}%" for s, a in (coverage[p] for p in POSITIONS)],
    ]
    if values[0] == values[1] or not (0 < gain("pooled", "ridge_player", "ridge_player_qb") < 0.01):
        raise SystemExit("Unexpected headline metrics; review the manuscript before export.")
    return values


def check_prose(pdf, values):
    text = " ".join(subprocess.check_output(["pdftotext", str(pdf), "-"], text=True).split())
    missing = [v for v in values if v not in text]
    if missing:
        raise SystemExit(f"Manuscript prose does not contain recomputed values: {missing}")
    return text


def build(args):
    video = https_url(args.video_url, "video") if args.video_url else None
    code = https_url(args.code_url, "code") if args.code_url else None
    if not CODE_ZIP.is_file():
        raise SystemExit("Run scripts/package_final.py first to build the code archive.")
    with ZipFile(CODE_ZIP) as archive:
        stale = [rel for rel in ("paper/final_paper.tex", "scripts/export_final_paper.py", "REPRODUCE.md")
                 if archive.read(rel) != (ROOT / rel).read_bytes()]
    if stale:
        raise SystemExit(f"Code archive is stale for {stale}; rerun scripts/package_final.py.")
    metrics = {(r["season"], r["position"], r["model"]): r
               for name in ("validation_metrics.csv", "test_metrics.csv") for r in read_rows(name)}
    intervals = {(r["reference"], r["candidate"], r["method"]): r
                 for r in read_rows("validation_uncertainty.csv")}
    prose = expected_prose(metrics, intervals)
    basename = "Liu_Allen_FinalPaper" if video else "Liu_Allen_FinalReview"
    out = ROOT / "output/pdf" / f"{basename}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    renders = ROOT / "tmp/pdfs" / basename
    renders.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="ese4380-paper-") as temp:
        work = Path(temp)
        write_tables(work, metrics, intervals)
        draw_figure(work, metrics, intervals)
        (work / CODE_ZIP.name).write_bytes(CODE_ZIP.read_bytes())  # pdfattach stores this basename
        name = tex_text(CODE_ZIP.name)
        where = (r"at \url{" + tex_url(code) + "} and " if code else "") + \
            r"as the \texttt{" + name + r"} attachment embedded in this PDF (open the viewer's attachments panel)"
        (work / "code_access.tex").write_text(r"The code archive is available " + where + ".\n")
        if video:
            lines = [r"\textbf{Summary video:} \href{" + tex_url(video) + "}{"
                     + r"\nolinkurl{" + tex_url(video) + "}}"]
            if code:
                lines.append(r"\textbf{Code repository:} \href{" + tex_url(code)
                             + "}{" + r"\nolinkurl{" + tex_url(code) + "}}")
            (work / "video_link.tex").write_text(
                r"\begin{center}\small " + r" \\ ".join(lines) + r"\end{center}" + "\n")
        env = {**os.environ, "TEXINPUTS": f"{work}:{ROOT / 'paper'}:"}
        for _ in range(2):
            log = subprocess.run(
                ["xelatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error",
                 f"-jobname={basename}", str(ROOT / "paper/final_paper.tex")],
                cwd=work, env=env, capture_output=True, text=True, check=False,
            )
            if log.returncode:
                raise SystemExit(log.stdout + log.stderr)
        (renders / "build.log").write_text(log.stdout)
        pdf = work / "attached.pdf"
        subprocess.run(["pdfattach", str(work / f"{basename}.pdf"), str(work / CODE_ZIP.name), str(pdf)],
                       check=True)
        links = subprocess.check_output(["pdfinfo", "-f", "1", "-l", "1", "-url", str(pdf)], text=True)
        for url in filter(None, (video, code)):
            if url not in links and quote(url, safe="%:/?&=+#@.,-_~!$*'();") not in links:
                raise SystemExit(f"Exported PDF has no matching page-one link for {url}.")
        check_prose(pdf, prose)
        attached = subprocess.check_output(["pdfdetach", "-list", str(pdf)], text=True)
        if CODE_ZIP.name not in attached:
            raise SystemExit("Code archive was not embedded in the PDF.")
        detached = work / "detached.zip"
        subprocess.run(["pdfdetach", "-save", "1", "-o", str(detached), str(pdf)], check=True)
        if detached.read_bytes() != CODE_ZIP.read_bytes():
            raise SystemExit("Embedded code archive differs from the packaged archive.")
        out.write_bytes(pdf.read_bytes())
    subprocess.run(["pdftoppm", "-scale-to", "1200", "-png", str(out),
                    str(renders / "page")], check=True)
    pages = subprocess.check_output(["pdfinfo", str(out)], text=True)
    print(out, next(line for line in pages.splitlines() if line.startswith("Pages")),
          f"| prose values verified: {len(prose)} | embedded {CODE_ZIP.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--video-url", help="Hosted final video URL for the page-one link")
    mode.add_argument("--review", action="store_true", help="Build a local review copy without a video link")
    parser.add_argument("--code-url", help="Optional hosted code-archive URL, shown on page one and in the paper")
    build(parser.parse_args())
