#!/bin/sh
# Tracked-changes PDFs (latexdiff) of revision 5 against revision 4. Run after build_revision5.py and latexmk.
set -e
cd "$(dirname "$0")"
mkdir -p tracked_changes && cp references.bib tracked_changes/ && rm -rf tracked_changes/figures && cp -r figures tracked_changes/figures
for f in final_manuscript final_supplementary; do
  perl /d/LATEX/scripts/latexdiff/latexdiff-so --type=UNDERLINE --math-markup=whole --graphics-markup=none --disable-citation-markup --append-safecmd="path,url" --exclude-textcmd="section,subsection,paragraph" "base_revision_4/$f.tex" "$f.tex" > "tracked_changes/${f}_tracked.tex" 2> "tracked_changes/$f.latexdiff.log"
  (cd tracked_changes && latexmk -pdf -interaction=nonstopmode "${f}_tracked.tex" > "$f.build.txt" 2>&1 < /dev/null || true)
done
