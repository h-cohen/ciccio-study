Objective: build paper/main.tex (now ICML 2027 two-column style, icml2027.sty in paper/) and report layout problems. Do NOT edit any .tex/.sty/.bib file.
Run in paper/: pdflatex, bibtex, pdflatex, pdflatex on main.tex.
Report (<=25 lines): (1) errors / undefined refs or citations; (2) total pages and the page where the "Impact Statement" heading starts (main body must be <=8 pages before it; references/appendix excluded); (3) every Overfull \hbox > 1pt with source file+line and which table/figure it is; (4) for each table and figure: page number and whether it fits column width (3.25in); (5) any bibtex warnings.
Allowed to write: paper/main.pdf and LaTeX build artifacts only.
Extra check: list the page of every float (Table 7, Figure 3, Table 9) and the page where "References" starts. All main-body floats must be on pages <= 8 and before the Impact Statement/References pages ideally; the appendix (Table 8) goes after References.
