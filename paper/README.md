# Paper (LaTeX)

Our paper in the SAGE journal class (`sagej.cls` v1.20). Content plan: [`../docs/PAPER_OUTLINE.md`](../docs/PAPER_OUTLINE.md).

```bash
cd paper
latexmk          # -> build/main.pdf
latexmk -pvc     # rebuild on every save
latexmk -C       # clean
```

| File | Content |
| --- | --- |
| `main.tex` | Title, authors, abstract, order of the sections |
| `sections/` | One file per section; the first line names the source doc |
| `figures/` | Figures |
| `references.bib` | Bibliography, started as a copy of `../references/references.bib` |
| `sagej.cls`, `SageH.bst`, `SageV.bst` | SAGE files. Do not change them (their license forbids it for the class) |
| `sage-template/` | SAGE guidelines and terms of use |
