from pathlib import Path

rapport = Path("rapport.md")
contenu = rapport.read_text(encoding="utf-8")

captures = [
    (
        "<!-- PERFETTO_RAW : capture à insérer après examen de traces/raw-w3.json -->",
        "raw-w3.png",
        "Trace Perfetto - images originales"
    ),
    (
        "<!-- PERFETTO_SMALL : capture à insérer après examen de traces/small-w3.json -->",
        "small-w3.png",
        "Trace Perfetto - images redimensionnees"
    )
]

for marqueur, fichier, titre in captures:
    image = Path("images") / fichier

    if image.exists():
        if marqueur in contenu:
            contenu = contenu.replace(
                marqueur,
                f"![{titre}](images/{fichier})"
            )
            print(f"[OK] {fichier} integre")
        else:
            print(f"[INFO] {fichier} : marqueur absent ou deja remplace")
    else:
        print(f"[MANQUANT] {image}")

rapport.write_text(contenu, encoding="utf-8")
