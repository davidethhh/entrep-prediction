# Simulated submission, round 2 — consolidated outcome (7 Dec 2026)

**Status (7 Dec, final): groups A, B and C done, including B7 (robustness checks xi–xvii moved to the supplement with summary Table 12), B8 pruning of the bibliography and C6 (no coder disagreements). Nothing open on Claude's side; D3 (public repository, tagged release) remains with David. Overleaf main 34 pp., supplement 35 pp., 0 errors; number check 545/0.**

Package reviewed: main.tex (33 pp. in Overleaf, 11 tables, 4 figures), supplement.tex (27 pp., 30 tables, 5 figures), references.bib, results/*.csv, scripts, src. Four fresh agents with no access to round 1 or to the writing sessions.

## Decisions
| Role | Decision | Confidence |
|---|---|---|
| Handling editor (desk) | Return for technical fixes (author-side, no re-analysis), then external review. "Quality is well above the desk-reject bar." | — |
| Reviewer 1, quantitative methods | **Minor revision** | 4/5 |
| Reviewer 2, entrepreneurship / higher education | **Major revision** (framing, literature, length) | 4/5 |
| Reviewer 3, educational data science / IR | **Minor revision** | 4/5 |

Numbers: editor checked ~110, R1 "more than 150", R3 "over 60" (recomputed sample flow and pooled AUC from raw). **Substantive numerical errors: 0.** One wrong descriptive claim (campus CI "widest intervals", 4.1), two rounding slips (T2b upper CI +0.089 vs 0.090; slope 0.99 vs 1.00 — both come from 4-decimal CSV rounding), and two descriptive inaccuracies (HGB "selected most often"; Table S15 caption).

Movement since round 1: R1 and R3 moved from major to minor; the editor from "fixes" to "fixes then review" with explicit praise; R2 stays at major but now on framing/length/literature rather than on analysis (round 1 R2 asked for analyses that are now done and acknowledged).

## A. Mechanical fixes raised by ≥ 2 reviewers or plainly correct (do now)
A1 4.1: "whose extremes (Estado de México and Puebla) have the widest intervals" is false (widest: Laguna, Chihuahua). Delete the clause. [Ed, R3]
A2 Table citation order: Table 6 (tab:shap) is first cited in 2.1 (my Bergmann sentence), Table 2 (predictors-theory) in 2.3, Table 10 (tte) in 3.10 — all before Tables 1/4–9. Replace the forward references with section references. [Ed]
A3 Supplement: "(Section 3.9, items x–xvii)" → 3.10. [Ed, R1, R3]
A4 Table S15 caption ("discrete-time model only") stale. [R1, R3]
A5 3.6: HGB configuration "selected most often" → "modal value of each hyperparameter (the configuration of fold 0)"; list per-fold selections in Table S5. [R1, R3]
A6 5.4: "add 0.044 (0.672 to 0.715)" mixes protocols → "0.671 to 0.715". [Ed, R1]
A7 5.4: "removes 0.039 ... the remaining 0.072" vs 0.112 − 0.072 = 0.040 in displayed numbers → write "0.040" with the displayed values, or give unrounded. [Ed]
A8 Footnote: top-decile 40.2%/2.09 (fold means, Table 4) vs 40.0%/2.08 (pooled, S20). [R1, R3]
A9 Note: ever-founded n = 21,711 (Table 5) vs 21,432 (Table S9): the 279 respondents without graduation year. Add the two rows (279 no-year; 3,887 cohorts 2019–2022) to Table 3. [R1, R3, Ed]
A10 Supplement section title "Checks added after the first round of review" and Methods "after the first internal review" → "Additional robustness checks (pre-specified before computation)". [R3]
A11 Supplement: Figure S1, Tables S11, S13–S19 never cited from the article → add citations where discussed (3.2, 4.3, 4.5) [Ed]; Table S2 typeset before S1 (float order) [Ed]; orphan headings p. 13 [Ed].
A12 Remove the "working draft" running header. [Ed, R2]
A13 3.10 item (xiv) missing "and" after the parenthesis; 1 ¶2 "largest of the three papers" after four citations → "of the three ML studies". [Ed]
A14 References: add URLs for lundberg2017, pedregosa2011, elam2023, garciagarza2013. [Ed]
A15 Table 9 dagger without footnote; Table S9 duplicate 10-year rows; Table S3 Q42_12 line break; Table S5 overruns margin. [R3, Ed]
A16 Ethics: say who determined that review was not required (institution's data-governance / alumni office under its data-use arrangement). [Ed, R3] — needs David/Neil wording.
A17 Keywords: add "data leakage", "family business", "Mexico". [R2]
A18 PIS: "architecture or business" → "architecture, art and design, or business". [R2]
A19 Intro "Two earlier studies at Tec" vs three discussed. [R2]
A20 Table 2 cohort row: Merida & Rocha 2021 mischaracterized → replace or drop. [R2]
A21 Table S1: Guerrero 2020 "academic entrepreneurship" label. [R2]

## B. Framing points raised by two reviewers independently (decide with David; text only)
B1 **"0.67 is best read as a lower bound" contradicts the recall limitation.** R1 (major 1) and R2 (major 5) both object: eleven of fifteen predictors are 2023 recalls, and recall of "father owner" by a respondent who co-owns the family firm inflates, not deflates, the AUC. Fix: symmetrize ("the recalled values could overstate or understate what admissions records would give; the direction cannot be established here"); move the four-registry/eleven-recalled statement to 3.3 (already partly there); offer the registry-only model (0.633, Table S23) as the recall-free reference in 5.1. Delete "institutional predictability" and "in time to act".
B2 **"Ceiling" and the 0.63–0.70 band.** R1 (major 2): reserve the plateau statement for perturbations of the primary outcome (0.65–0.68) and report outcome-definition variants as separate findings; qualify "ceiling" in the title ("for these records") or use "plateau". R2 (major 5) agrees. R3 (major 1) wants the strict-target 0.635 shown next to 0.67 in abstract/Table 4/5.1.
B3 **Parental-occupation construct** (R2 major 3): rename row 1 of Table 2 "parental business ownership (family firm, role models and resources not separable here)"; hedge "role models rather than resources"; cite Criaco 2017 and wealth-constraint literature as rivals; state how the variable enters the models (full one-hot, binary only in interaction/fairness analyses); report the null gender × mother-ownership interaction as a non-replication of same-sex transmission.
B4 **Gender paragraph** (R2 major 4): reconcile GEM regional near-parity (necessity-driven) with the 14.5% vs 22.5% gap here; name the fairness metrics (equal AUC; recall gap = equal-opportunity violation; selection gap = demographic-parity violation); cite Jennings & Brush 2013.
B5 **Program-evaluation baseline** (R2 major 7, R3 major 2): reduce to one conditional sentence; cite selection literature (Oosterbeek 2010; von Graevenitz 2010); R3: say which covariates belong in a baseline and that the level must be refit per cohort.
B6 **Contamination gradient interpretation** (R2 major 6): T2a residual (senior positions, direct reports) is often the founding itself → T2 closer to T3; soften the implication that GEM ML papers' 0.9 arise by this mechanism.
B7 **Length** (R2 major 9, Ed optional 3): ~15–16k words; move 3.10 (vii),(xi)–(xvii) and their 4.5 paragraphs to the supplement with a one-page summary table; state each number once. R1/R3 did not ask for cuts.
B8 **Literature** (R2 major 2): GUESSS Mexico/LatAm reports; Lederman 2014 / Kantis / Amorós; liquidity constraints (Evans & Jovanovic 1989; Hurst & Lusardi 2004); gender (Jennings & Brush 2013; Thébaud 2015; family-firm daughters); EE evaluation/selection (Oosterbeek 2010; von Graevenitz 2010; Martin 2013; Fairlie 2015); hybrid entrepreneurship (Folta 2010); cite Breznitz & Zhang 2020 and Criaco 2017 (already in bib); prune 46 uncited bib entries.
B9 **Context** (R2 major 8): 3.1 one or two paragraphs more: elite private system, scholarship merit+need, Monterrey family-business culture, informality and what "founded a company" may include; move GEM-Mexico sentence from 2.1 to 3.1.

## C. Small new analyses requested (all from existing files; ~1 h)
C1 FPR by group at top decile, full model; selection/recall/FPR by group for the 14-predictor (no-gender) model (R1 major 3). OOF file for the no-gender model needs saving (script 22 subsets part).
C2 Skip-pattern leakage: for each structured tier, share of rows with any missing added item and AUC of T0 + the tier's missing indicators alone (R1 major 4).
C3 Calibration by group and subgroup AUC for father's ownership and scholarship (R3 major 2).
C4 Founder over-response by gender × father ownership: reweight founders under response ratios 1.5–3, report AUC and gaps (R3 major 3).
C5 Per-fold hyperparameter table (R1/R3 minor); permutation importance with 10 permutations per fold (R1 minor 8); registry-only 0.633 quoted in 5.1 (R1).
C6 Audit disagreement count: how many of 226 columns were initially classified differently (R1 minor 9) — needs David.

## D. Items for David and Neil
D1 Ethics wording: who determined no review was needed (A16).
D2 Audit disagreement count (C6).
D3 Repository public, tagged release / archived DOI at acceptance (R1, R3, Ed).
D4 Title: keep "A Predictive Ceiling" or qualify ("... for a University Alumni Cohort's Pre-Graduation Records") / "plateau" (B2).
