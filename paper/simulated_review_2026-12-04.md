# Simulated submission to Cogent Education — consolidated outcome (4 Dec 2026)

Package reviewed: main.tex (28 pp, 10 tables, 4 figures), supplement.tex (19 tables, 5 figures), references.bib, all results/*.csv, figures. Four independent agents with no access to the writing sessions.

## Status (updated 5 Dec 2026)
- **Group A: done.**
- **Group B: done** (B1–B14) — script `scripts/22_reviewer_checks.py`; Table 11 (cohort-forward) in the main text; Tables S20–S30 in the supplement; Methods 3.3, 3.4, 3.9 (x)–(xvii); Results 4.5; Discussion 5.1–5.4 and Limitations. B9 resolved by correction: the SVM's 0.599 came from fitting without class weights; with class_weight = balanced and a gamma grid it reaches 0.672 [0.662, 0.683], identical to LR. An independent audit of the added material (5 Dec) found and fixed four numerical problems (see CHANGES).
- **D4 closed:** Cogent Education is single-anonymous (DOAJ), no anonymized manuscript needed. Cover letter draft in `paper/cover_letter_draft.md`.
- **Group C: done (7 Dec), C1–C9 approved sentence by sentence; see CHANGES.**
- **Open: D1–D3, D5 (David and Neil).**

## Decisions
| Role | Decision | Confidence |
|---|---|---|
| Handling editor (desk) | Return to authors for technical fixes before external review (scope fit confirmed: Higher Education section; "would very likely survive review on scientific grounds") | — |
| Reviewer 1, quantitative methods | Major revision | 4/5 |
| Reviewer 2, entrepreneurship / higher education | Major revision | 4/5 |
| Reviewer 3, educational data science / institutional research | Major revision | 4/5 |

Numbers: all four verified numbers against the CSVs (R1 25+, R3 20 groups, editor "well beyond ten"); **no numerical error in the main text or main tables**. One supplement bug found by all four: Table S14 column groups swapped (fixed in script 19 today).

## A. Mechanical fixes (no new analysis) — raised by ≥2 reviewers unless noted
A1 Table S14 headers swapped → fixed (script 19 reindex).
A2 Figure 2 (SHAP direction) caption claims "shared axis", "n per level", "raw margin"; figure shows none → rewrite caption.
A3 Figure S4 caption promises panel (b) permutation importance; figure has one panel, 12 of 15 predictors → fix caption.
A4 Text cites Figure 1 for campus AUCs; figure has no campus rows → cite Table S7 for campus.
A5 Methods 3.3 "the two authors" (three authors now) + no coding protocol → state who coded, how disagreements were resolved [needs David].
A6 16 PRE columns (Table 1) vs 15 predictors → add the degree-level clause in 3.3 and Table 1 note.
A7 Heaping sentence (4.5, 5.6): "37% for events 3–5 years old" compared against 20% is wrong; expected for 2018–2020 is 33% → rewritten with the new expected-share column (script 17 extended: by recency and decade).
A8 Supplement cross-refs "Section 2.2"/"Section 3.3" wrong; raw CSV path in 4.5 → "Table S12"; p = 0 in S18 → "< .001".
A9 Hazard sample sizes 19,898 / 20,563 and ever-founded 21,432 vs 21,711 not derivable from Table 3 → add the 279 respondents without graduation year to the flow, footnote.
A10 "dropped" (3.9) vs "censored at graduation" (Table 10 note) for no-year founders → one wording.
A11 Strict target 0.634 (nested) vs 0.635 (fixed-setting); engineered features "+0.001" vs "0.0005" → one value or a footnote.
A12 Abstract: "0.63–0.70" silently excludes ever-founded 0.72; "which is how retrospective surveys overstate" → "illustrates how"; add qualifier that the ceiling is for these records.
A13 Ayala-Gaytán comparison: state that no-year founders are counted as not founding in that comparison.
A14 Stray line break before ". These studies" (2.1); orphan "Age was captured…" sentence in 3.1 → move to 3.4.
A15 "Equally accurate" → "equally discriminating / same AUC"; "Discrimination is the same" → "similar, within 0.06".
A16 Age-capping sentence (4.2) is vacuous (winsorising does not change quartiles) → exclude >26/>30 instead or drop.
A17 MLP "interval excluding zero", GPA ever-founded gain → "nominal 95% interval"; one sentence on exploratory status.
A18 Table 2 contains a results verdict ("Hypothesis not supported…") → move to 4.2.
A19 Table S2 response rate 8.9% by gender vs 8.7% overall (denominators) → footnote.
A20 "enrollment"/"enrolment" spelling; Fragile Families cited three times; "26% have ≥1 failed unit" (0.2553 → 25.5%).
A21 Figure S5 legend/axis; Figure S1 clipped label and Spanish labels (supplement figures).

## B. New analyses requested (all doable from existing data; estimated effort)
B1 **Cohort-forward (temporal) validation** — train ≤2008, test 2009–2013 and 2014–2018; AUC, calibration slope/intercept. Asked by R1, R3 (and implied by editor). ~1 h.
B2 **Operating-point fairness table** — at top 10%/20%: selection rate, precision, recall/FNR by gender and by father's business ownership. R1, R3. ~20 min (from OOF predictions).
B3 **Calibration slope/intercept within gender, school, decade** (+ HGB by decade). R1, R3. ~20 min.
B4 **T2a without the "Owner" position and firm-size "self-employment" options; T1c without Q46#1_2** (both items are partly outcome-defined). R1, R2, R3. ~30 min.
B5 **Registry-only predictor subset** (gender, school, program, campus, graduation year): what the institution literally held. R2. ~15 min.
B6 **Model without gender** (proxy test for the fairness argument). R3. ~15 min.
B7 **H = 4 / exclude the 2018 cohort** (window not fully observed in Feb–Mar 2023). R3. ~20 min.
B8 **Owner vs all other fathers, and self-employed (owner+trader+freelancer) vs employed contrasts; share with an owner father (26%)**. R2. ~10 min (descriptives).
B9 SVM: tune gamma or drop. R1, R2, R3. Drop = 5 min; retune = hours.
B10 MNAR shift sensitivity for the imputed founding years (±2 years). R1. ~30 min.
B11 Raked-weights sensitivity (gender × school × campus × decade) and a founder-over-response bound. R3, R2. ~1 h.
B12 Threshold/precision-at-k table or decision curve (5–30%). R1, R3. ~20 min.
B13 Missingness per predictor; number of one-hot columns; final LR coefficients table (TRIPOD). R3. ~30 min.
B14 Column-probe outcome/population statement (graduation year 0.657 is the ever-founded value). R1, R3. text only.

## C. Framing (text, decide sentence by sentence)
C1 "Records the university held" vs 2023 self-reports of fixed values: distinguish value-timing from measurement-timing; add recall of parental occupation as a limitation. R2 (M1), R3 (M6).
C2 Carry the "ceiling for these records" qualifier into abstract, PIS, 5.1 close, conclusion; state 0.67 is a lower bound on institutional predictability. R1, R2, editor.
C3 Programme-evaluation "baseline": self-selection into programmes, cohort miscalibration, succession → reword to "composition-adjusted expected rate that can flag, not establish, an effect". R2 (M4), R3 (M3d).
C4 T1a (recalled competencies) is not pure inflation: upper bound on what prospectively measured competencies could add. R1 (M2).
C5 Parental-occupation construct: owner-vs-employee is the widest contrast; trader/freelancer; succession caveat moved up. R2 (M2).
C6 Tec context paragraph for international readers (private, selective, multi-campus, ecosystem programme, scholarships, schools). R2 (M8).
C7 Literature: GUESSS / Zellweger et al. 2011 (succession vs founding), entrepreneurial self-efficacy (Zhao et al. 2005; BarNir et al. 2011), Mexico necessity vs opportunity (GEM Mexico), Bergmann et al. in text. R2 (M7).
C8 Gradient written as a numbered reusable procedure; tier ordering is a judgement. R3 (M7).
C9 Bootstrap pooling of two repeats; CI interpretation sentence. R1 (M6).

## D. Items only the authors can settle
D1 Ethics approval wording / committee reference (all four flagged the %% CONFIRM).
D2 Informed-consent clause vs Qualtrics text.
D3 Who classified the 226 items and how (A5).
D4 Anonymized file + separate title page if the journal's track is double-anonymous; anonymized repository link.
D5 Repository public at submission; commit/tag and package versions stated.
