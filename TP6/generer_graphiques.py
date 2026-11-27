#!/usr/bin/env python3
"""TP6 CSC8607 — graphiques reproductibles à partir des CSV produits sur le cluster.

Utilisation :
    python generer_graphiques.py
    python generer_graphiques.py --input-dir . --output-dir images

Dépendance : matplotlib (aucun GPU, pandas ni torch requis).
Les figures sont enregistrées en PNG à 180 dpi ; les fichiers CSV sont lus,
mais ne sont jamais modifiés.
"""

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Fonctionne aussi sur un serveur distant sans écran.
import matplotlib.pyplot as plt
import numpy as np


def read_rows(path):
    if not path.exists():
        print(f"[ATTENTION] CSV absent : {path}")
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def num(row, column, default=float("nan")):
    try:
        return float(str(row.get(column, "")).replace(",", "."))
    except (TypeError, ValueError):
        return default


def indexed(rows, key="tag"):
    return {r.get(key, ""): r for r in rows}


def available_rows(mapping, keys):
    present = [(key, mapping[key]) for key in keys if key in mapping]
    missing = [key for key in keys if key not in mapping]
    if missing:
        print("[ATTENTION] Données absentes : " + ", ".join(missing))
    return present


def save(fig, output_dir, filename):
    fig.tight_layout()
    dest = output_dir / filename
    fig.savefig(dest, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("[OK]", dest)


def chart_bars(output_dir, filename, title, labels, values, ylabel, *, rotate=0,
               size=(10, 4.8), format_value="{:.1f}"):
    if not values:
        return
    fig, ax = plt.subplots(figsize=size)
    pos = np.arange(len(values))
    bars = ax.bar(pos, values, width=0.65)
    ax.set_title(title, fontsize=13, pad=15)
    ax.set_ylabel(ylabel)
    ax.set_xticks(pos, labels, rotation=rotate, ha="right" if rotate else "center")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ymin = min(0, min(values))
    ymax = max(values)
    ax.set_ylim(ymin, ymax * 1.18 if ymax else 1)
    for bar, value in zip(bars, values):
        ax.annotate(format_value.format(value),
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
    save(fig, output_dir, filename)


def chart_grouped(output_dir, filename, title, categories, left, right,
                  left_label, right_label, ylabel):
    if not categories:
        return
    x = np.arange(len(categories))
    width = 0.34
    fig, ax = plt.subplots(figsize=(10.4, 5.0))
    first = ax.bar(x - width / 2, left, width, label=left_label)
    second = ax.bar(x + width / 2, right, width, label=right_label)
    for group in (first, second):
        for b in group:
            ax.annotate(f"{b.get_height():.1f}",
                        (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 4), textcoords="offset points", fontsize=8, ha="center")
    ax.set_xticks(x, categories)
    ax.set_title(title, fontsize=13, pad=15)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(max(left), max(right)) * 1.22)
    save(fig, output_dir, filename)


def get_train_from_logs(input_dir):
    logs = sorted((input_dir / "logs").glob("tp6-train-*.out"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    pattern = re.compile(r"epoque\s+(\d+)\s*:\s*([\d.]+)\s*s\s*\(([\d.]+)\s*img/s\),\s*top-1\s+val\s*=\s*([\d.]+)")
    for path in logs:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        data = [(int(i), float(s), float(r), float(acc)) for i, s, r, acc in pattern.findall(text)]
        if data:
            return sorted(data)
    return []


def get_train(input_dir):
    rows = read_rows(input_dir / "results_train.csv")
    if rows:
        # Accepte plusieurs conventions de noms pour rendre le script réutilisable.
        epoch_keys = ("epoque", "epoch", "epoch_index")
        time_keys = ("epoque_s", "epoch_s", "temps_s", "time_s", "seconds")
        speed_keys = ("img_s", "images_s", "debit_img_s")
        acc_keys = ("top1_val", "top1", "val_top1", "accuracy")
        result = []
        for row in rows:
            def first_num(keys):
                return next((num(row, key) for key in keys if math.isfinite(num(row, key))), float("nan"))
            epoch, duration = first_num(epoch_keys), first_num(time_keys)
            speed, acc = first_num(speed_keys), first_num(acc_keys)
            if all(math.isfinite(v) for v in (epoch, duration, speed, acc)):
                result.append((int(epoch), duration, speed, acc))
        if result:
            return sorted(result)
    return get_train_from_logs(input_dir)


def main():
    parser = argparse.ArgumentParser(description="Génère les figures du rapport TP6")
    parser.add_argument("--input-dir", type=Path, default=Path("."),
                        help="dossier contenant results_*.csv et logs/")
    parser.add_argument("--output-dir", type=Path, default=Path("images"),
                        help="dossier où enregistrer les images PNG")
    args = parser.parse_args()
    src = args.input_dir.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    benches = indexed(read_rows(src / "results_bench.csv"))
    maxbatch = indexed(read_rows(src / "results_maxbatch.csv"))
    ddp = indexed(read_rows(src / "results_ddp.csv"))
    quant = read_rows(src / "results_quant.csv")
    q200 = {r["variante"]: r for r in quant if r.get("tag") == "calib200"}

    # 01 — Exercice 1
    items = available_rows(benches, ["ref-synth", "ref-raw"])
    chart_bars(out, "fig01_reference_fp32.png", "Ex. 1 — Débit FP32 de référence",
               ["Synthétique" if key == "ref-synth" else "Images réelles" for key, _ in items],
               [num(row, "img_s") for _, row in items], "Images / seconde")

    # 02 — Exercice 2
    raw_items = available_rows(benches, [f"raw-w{i}" for i in range(4)])
    small_items = available_rows(benches, ["small-w0", "small-w3"])
    if raw_items or small_items:
        fig, ax = plt.subplots(figsize=(9.2, 4.8))
        if raw_items:
            x = [int(tag.split("w")[-1]) for tag, _ in raw_items]
            y = [num(row, "img_s") for _, row in raw_items]
            ax.plot(x, y, marker="o", linewidth=2, label="JPEG d'origine (raw)")
        if small_items:
            x = [int(tag.split("w")[-1]) for tag, _ in small_items]
            y = [num(row, "img_s") for _, row in small_items]
            ax.plot(x, y, marker="s", linewidth=2, label="JPEG réduits (small)")
        if "raw-w3-nopin" in benches:
            ax.scatter([3], [num(benches["raw-w3-nopin"], "img_s")], marker="x", s=95,
                       label="Raw, 3 workers sans pin_memory")
        ax.set_xticks([0, 1, 2, 3])
        ax.set_title("Ex. 2 — Influence des workers et du chargement", fontsize=13, pad=15)
        ax.set_ylabel("Images / seconde")
        ax.set_xlabel("Nombre de workers")
        ax.legend()
        ax.grid(alpha=0.2)
        save(fig, out, "fig02_dataloader_workers.png")

    # 03 — Exercice 3 : optimisations synthétiques
    order = [("fp32-synthetic", "FP32"), ("tf32-synthetic", "TF32"),
             ("bf16-synthetic", "BF16"), ("bf16-cl-synthetic", "BF16 + CL"),
             ("bf16-cl-compile-synthetic", "BF16 + CL\n+ compile")]
    good = [(tag, label) for tag, label in order if tag in benches]
    chart_bars(out, "fig03_optimisations_gpu.png", "Ex. 3 — Optimisations du calcul (synthétique)",
               [label for _, label in good], [num(benches[tag], "img_s") for tag, _ in good],
               "Images / seconde", size=(11, 5))

    # 04 — Exercice 3 : débit réel compilé / non compilé
    candidates = [("raw", 1), ("raw", 3), ("small", 1), ("small", 3)]
    candidates = [(name, workers) for name, workers in candidates
                  if f"bf16-cl-{name}-w{workers}" in benches
                  and f"bf16-cl-compile-{name}-w{workers}" in benches]
    if candidates:
        chart_grouped(out, "fig04_compile_donnees.png",
                      "Ex. 3 — torch.compile selon les données et les workers",
                      [f"{name} / {workers} worker{'s' if workers > 1 else ''}" for name, workers in candidates],
                      [num(benches[f"bf16-cl-{name}-w{workers}"], "img_s") for name, workers in candidates],
                      [num(benches[f"bf16-cl-compile-{name}-w{workers}"], "img_s") for name, workers in candidates],
                      "BF16 + channels_last", "BF16 + channels_last + compile", "Images / seconde")

    # 05 — Exercice 3 : compilation
    compile_order = [("bf16-cl-compile-synthetic", "Synthétique"),
                     ("bf16-cl-compile-raw-w1", "Raw / 1 w"),
                     ("bf16-cl-compile-raw-w3", "Raw / 3 w"),
                     ("bf16-cl-compile-small-w1", "Small / 1 w"),
                     ("bf16-cl-compile-small-w3", "Small / 3 w")]
    choices = [(tag, lab) for tag, lab in compile_order if tag in benches]
    chart_bars(out, "fig05_cout_compilation.png", "Ex. 3 — Temps de compilation initiale",
               [lab for _, lab in choices], [num(benches[tag], "compilation_s") for tag, _ in choices],
               "Secondes")

    # 06 — Exercice 3 : batch maximal
    mb = available_rows(maxbatch, ["ref-maxbatch", "maxbatch-bf16"])
    chart_bars(out, "fig06_batch_maximal.png", "Ex. 3 — Batch maximal sur H100 entier",
               ["FP32 standard" if tag == "ref-maxbatch" else "BF16 + channels_last" for tag, _ in mb],
               [num(r, "batch_max") for _, r in mb], "Images par batch", format_value="{:.0f}")

    # 07 — Entraînement court, données dans CSV ou log.
    train = get_train(src)
    if train:
        fig, ax = plt.subplots(figsize=(8.8, 4.7))
        x = list(range(len(train)))
        durations = [row[1] for row in train]
        bars = ax.bar(x, durations, width=0.6)
        ax.set_xticks(x, [f"Époque {row[0] + 1}" for row in train])
        ax.set_ylabel("Durée complète (s)")
        ax.set_title("Ex. 3 — Fine-tuning ResNet50 : deux époques", fontsize=13, pad=15)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(durations) * 1.23)
        for bar, row in zip(bars, train):
            ax.annotate(f"{row[1]:.1f} s\nTop-1 {row[3] * 100:.1f} %",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10)
        save(fig, out, "fig07_finetuning.png")
    else:
        print("[ATTENTION] Pas de valeurs de train exploitables (CSV ou logs/tp6-train-*.out)")

    # 08 — DDP
    ddp_tags = [("l4-x1", "1 L4"), ("l4-x2", "2 L4"),
                ("l4-x2-bf16hook", "2 L4 + hook"),
                ("l4-x1-accum8", "1 L4\naccum. 8"),
                ("l4-x2-accum8-bf16hook", "2 L4\naccum. 8 + hook")]
    ddp_selected = [(tag, label) for tag, label in ddp_tags if tag in ddp]
    chart_bars(out, "fig08_ddp_l4.png", "Ex. 4 — Débit global DDP sur NVIDIA L4",
               [label for _, label in ddp_selected], [num(ddp[tag], "img_s") for tag, _ in ddp_selected],
               "Images / seconde", size=(11, 5.1))

    # 09–10 — Quantification
    variants = [("fp32-eager", "FP32 eager"), ("fp32", "FP32 compilé"),
                ("bf16", "BF16 compilé"), ("int8", "INT8 compilé")]
    q_selected = [(tag, label) for tag, label in variants if tag in q200]
    chart_bars(out, "fig09_quant_latence.png", "Ex. 5 — Latence CPU à 4 threads (plus bas = mieux)",
               [label for _, label in q_selected], [num(q200[tag], "latence_ms") for tag, _ in q_selected],
               "Latence (ms / image)")
    chart_bars(out, "fig10_quant_taille.png", "Ex. 5 — Taille utile des poids selon la variante",
               [label for _, label in q_selected], [num(q200[tag], "taille_mo") for tag, _ in q_selected],
               "Taille des poids (Mo)")

    # 11 — Quantification : threads.
    q1 = {r["variante"]: r for r in quant if r.get("tag") == "threads1"}
    qcompare = [variant for variant in ("fp32", "int8") if variant in q1 and variant in q200]
    if qcompare:
        chart_grouped(out, "fig11_quant_threads.png", "Ex. 5 — Effet du nombre de threads CPU",
                      ["FP32 compilé" if key == "fp32" else "INT8 compilé" for key in qcompare],
                      [num(q1[key], "latence_ms") for key in qcompare],
                      [num(q200[key], "latence_ms") for key in qcompare],
                      "1 thread", "4 threads", "Latence (ms / image)")

    print("\nFigures générées dans :", out)
    print("Les captures Perfetto raw-w3.png et small-w3.png doivent être réalisées dans Perfetto.")


if __name__ == "__main__":
    main()
