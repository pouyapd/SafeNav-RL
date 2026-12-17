# Files to upload: Robotics and Autonomous Systems (prepared @@DATE@@; nothing uploaded)

Every file below is in this folder. Item-type names follow Elsevier's submission system; pick the closest entry in the journal's menu.

| # | File | Item type | Notes |
|---|---|---|---|
| 1 | `1_manuscript_source/final_manuscript.tex` | Manuscript (LaTeX source) | elsarticle class, `elsarticle-num` style |
| 1 | `1_manuscript_source/references.bib`, `final_manuscript.bbl` | LaTeX source | The `.bbl` lets the system build the references without BibTeX |
| 1 | `1_manuscript_source/figures/*.pdf` (@@NFIG@@ files) | Figure | Vector PDFs, fonts embedded. Captions are in the `.tex` |
| 2 | `2_manuscript.pdf` | Manuscript PDF, if the system asks for one | Built from exactly the files in 1 (isolated compile: @@PAGES@@ pages, 0 warnings) |
| 3 | `3_highlights.docx` | Highlights | 5 bullets, each at most 85 characters |
| 4 | `4_cover_letter.pdf` | Cover letter | Dated 18 December 2026. For another date, change `../editable_sources_not_for_upload/cover_letter.tex` and compile |
| 5 | `5_supplementary_material.pdf` | Supplementary material | Caption: *Supplementary material: configuration, recovery-layer parameters, pre-specification record and audits, additional round-4 results, timeout analysis, statistical procedures, additional first-round analyses, stall locations, relation to theory on filtered training, reproduction, obstacle counts, PPO-Lagrangian baseline and its correction, layout shifts.* |
| 6 | `6_supplementary_figure_scripts.zip` | Supplementary material | Caption: *Plotting scripts for Figures 2–6, 8 and 12–14.* Required: the Data availability statement and Section S10 say they are provided |

## To produce yourself in the submission system

| Item | Notes |
|---|---|
| Declaration of interest | Complete Elsevier's declarations tool ("I have nothing to declare") and upload the Word file it gives you |
| Vitae | Biography of at most 100 words in an editable file, and a passport-type photograph as a separate file |

## Form fields

- Title, abstract and keywords: copy from the `.tex`.
- Name, sole and corresponding author, e-mail, ORCID 0009-0000-6875-6275, affiliation "Independent Researcher" with your city, country and postal address.
- Data link: https://github.com/pouyapd/SafeNav-RL. Enter it only after the push described in `../AUTHOR_ACTIONS.md`.
