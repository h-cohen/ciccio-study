Objective: fix plot-label formatting in paper figures; rebuild paper PDF.
Task 1: find the script that generates paper/fig_memory_curve.png (grep scripts/ and src/ for the filename). The figure title currently shows plain text "A_T" ("CICCIO: final A_T vs retained state ..."). Change every plain-text "A_T" in titles/axis labels to proper math text (matplotlib mathtext: r"$A_T$"). Check paper/fig_wsens.png and paper/fig_overview.png generators for the same issue and fix if present. Regenerate only these PNGs into paper/ (no data/result changes; plotted numbers must stay identical).
Task 2: in paper/, run pdflatex+bibtex+pdflatex x2 on main.tex; report errors, undefined references/citations, and page count.
Allowed files: the plotting script(s), paper/fig_*.png, paper/main.pdf and LaTeX build artifacts. Forbidden: results/, experiments/results.jsonl, any .tex edits.
Report (<=15 lines): script path, lines changed, PNGs regenerated, LaTeX warnings/errors.
