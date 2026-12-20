# Version notes from the code comparison

## Canonical repo

`Horopter/ROB590` is the destination. It already holds the project history and the `Update_September` branch.

## main → v1.0

April 2026 tree: dataloaders, tests with fixture images, and the Corso YouTube annotator.

## Update_September → v1.1

Commit `71e049f` sits on top of `main` and adds:

- `docs/Corso Group YouTube Videos (Random Split 17) - Santosh.xlsx`
- `docs/Surgery Video Annotation Project  (1).pdf`
- `docs/Surgical Technique Differentiation.pdf`

The Python source is identical to `main`.

## ROB590-local-backup → v1.2

The November 2026 filtered backup keeps the same source hashes and adds:

- annotated draft workbook
- `cholec80-CVS.xlsx`
- `external/CHOLEC80-CVS-PUBLIC-main`

The filtered backup omitted the September PDFs and test fixture images. Browser cookies and local runtime files were omitted from the public version branch.
