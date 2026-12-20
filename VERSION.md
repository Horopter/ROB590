# Version 1.2 — local backup, 2026-11-05

Source: `Horopter/ROB590-local-backup` branch `archive/filtered-ROB590-20261105-220550`.

The dataloader and annotator source matches `ROB590` `main` / `Update_September`. This snapshot adds the annotated draft workbook, `cholec80-CVS.xlsx`, and the `external/CHOLEC80-CVS-PUBLIC-main` reference copy.

The filtered backup omitted the September PDFs and test fixture images. Those files remain on `Update_September` and `main`.

## Left out

- `corso_youtube_annotator/cookies.txt` — browser session cookies
- `corso_youtube_annotator/.env` — local annotator settings
- `.coverage` and `annotate_daemon.pid` — local runtime files
