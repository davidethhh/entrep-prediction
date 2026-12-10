"""Build paper/main_class.tex: the v2 manuscript with the remaining sections
drafted (abstract, public interest statement, discussion, limitations,
conclusion, declarations) and all working comments removed.

This is the class version of 30 Nov 2026.
"""
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "paper" / "main.tex"
DST = SRC.with_name("main_class.tex")
s = SRC.read_text(encoding="utf-8")


def block(start, end):
    i = s.index(start); j = s.index(end, i)
    return i, j


def replace_between(start, end, new, keep_end=True):
    global s
    i, j = block(start, end)
    s = s[:i] + new + (s[j:] if keep_end else s[j + len(end):])


ABSTRACT = r"""\begin{abstract}
Universities are increasingly judged on the ventures their graduates create, yet most published accuracies for predicting graduate founding rest on information that is only available after graduation. We ask how much a university could anticipate from what it knows while students are still enrolled. Using the 80th-anniversary alumni survey of Tecnol\'ogico de Monterrey (25,358 respondents, 226 items), we audited every item for the moment its value was fixed and kept 15 predictors determined at or before graduation. Among 16,792 undergraduates from cohorts graduating in 2018 or earlier, 19.2\% report founding a company within five years of graduation. Logistic regression reached an out-of-fold AUC of 0.672 (95\% CI 0.662--0.682); random forests, gradient boosting and a neural network did not improve on it, and the figure stayed between 0.63 and 0.70 under a strict post-graduation target, stricter definitions of founding, multiple imputation of missing founding years and a hazard model. Gender, father's occupation at enrollment and school account for 48\% of the attribution; women and men are predicted equally well, but at different levels. Adding items answered after graduation raised the AUC by 0.04 to 0.12, and administrative grades did not move the ceiling. Pre-graduation records identify a group twice as likely to found, but the signal is social origin rather than program: a diagnosis of unequal founding, not a screening tool.
\end{abstract}
"""

PIS = r"""\section*{Public Interest Statement}
Universities like to point to the companies their graduates start, and some now ask whether data could tell them in advance which students will become founders. This study tests that idea with a survey of more than 25,000 alumni of a large Mexican university. Using only information the institution already held while the students were enrolled, about two in ten graduates start a company within five years of finishing, and the group singled out by a statistical model reaches four in ten. That is a real difference, but it comes almost entirely from who the students are when they arrive: men, the children of business owners and students in architecture and business are the ones flagged. Grades add nothing. The study also shows that the much higher accuracies reported elsewhere come from using facts that are only known years after graduation. The practical message is that such data describe who already founds, not whom a university should support.
"""

DISCUSSION = r"""\section{Discussion}\label{sec:discussion}
%=====================================================================
The first result is a ceiling. With the fifteen items that Tecnol\'ogico de Monterrey held on its students before they graduated, discrimination of founding within five years reaches an AUC of about 0.67 and goes no higher: four model families agree to within 0.01, a support vector machine does worse, and the value barely moves when the window is set at three, seven or ten years on the same cohorts (0.672, 0.660 and 0.654). The model is well calibrated (slope 1.00) and the top decile of predicted risk founds at twice the base rate, so the problem is not that the predictions are wrong on average but that the ranking is coarse. This is the pattern found when life outcomes are predicted from many background variables \citep{salganik2020} and when university dropout is predicted from pre-entry records alone \citep{matz2023,cannistra2022}: the information that exists before the fact leaves most of the variation unexplained. Our contribution is to give a number for graduate founding under a timing rule that is auditable, so that later work has a reference point that does not depend on what was collected afterwards.

What the fifteen predictors carry is mostly social origin. Gender, the father's occupation at the time of enrollment and the school of study account for close to half of the attribution in both the linear and the tree model; program, campus, age at graduation and the mother's occupation share most of the rest, and parental education and financial aid add little once occupation is in the model. The descriptive gaps are large: 27\% of alumni whose father owned a business founded within five years against 13\% of those whose father was an employee, and the figures for mothers are 30\% against 16\%. This reproduces, in a Latin American private university, the intergenerational transmission documented with register data in Scandinavia and the United States \citep{lindquist2015,hoffmann2015,vladasel2021} and the specific role of mothers \citep{greene2013}. It does not reproduce the family-resources account in which parental education and household wealth matter in their own right \citep{jayawarna2014a,jayawarna2014b}; in these data they are absorbed by occupation. Age at graduation is the one predictor that is new in this setting. Older graduates found more, from 14\% in the youngest quintile to 26\% in the oldest, but age at graduation mixes delayed graduation, part-time study and founding during studies, and the survey cannot separate them.

A model whose signal is social origin should be read as a diagnosis rather than as an instrument. Discrimination is the same for women (0.656) and men (0.658), across schools (0.64 to 0.68) and across campuses (0.62 to 0.69), so the model is not worse for any group. But the predicted levels reproduce the observed gaps: the mean predicted probability is 0.146 for women and 0.224 for men. A score of this kind used to allocate incubation places, mentoring or seed funding would direct them to men and to the children of business owners, which is the population that already founds. The appropriate use is the opposite one: to show how much of the institution's founding outcome is settled by who enrolls, and therefore how much room programs have. The same caution applies to the entrepreneurship-support literature that proposes targeting students by predicted propensity \citep{kapoor2023,tsou2023}. All relationships reported here are associations in a single cohort survey; none is a causal effect of gender, family or field.

The outcome definition changes the level but not the ranking. Stricter definitions of founding are more predictable, not less: 0.682 when at least one company is still operating, 0.701 when the respondent founded two or more, against 0.672 for any founding. Stricter timing goes the other way: when only companies founded after the graduation year count, the AUC falls to 0.635 and the base rate to 14\%. Background therefore predicts persistent and serial founding better than a single venture, and the most predictable part of early founding is the part that overlaps with the student years. This matches the finding that family business background is associated more with sustained than with transient entrepreneurial activity \citep{guerrero2018,ayalagaytan2024,piva2022,meoli2020}.

The hazard of first founding is flat. Apart from the first year after graduation, which includes companies founded in the graduation year itself, the yearly rate stays between 2\% and 4\% for two decades, and the discrete-time and Cox models recover the same discrimination as the five-year classifier (0.662 and a concordance of 0.64). There is no early peak that a five-year window would be capturing, and no later wave that it would be missing. The window used in the institutional literature \citep{merida2021,roszkowska2025} is a convention; the results do not depend on it.

Cohort differences deserve care. Graduates of 2015 to 2018 report founding within five years at 24\%, against 16\% for the 1995 to 2009 cohorts, which is consistent with the increase documented by \citet{ayalagaytan2024} for the same institution. Two observations qualify it. Graduation year alone discriminates at chance on cohorts graduating in 2013 or earlier (0.49), so the rise is confined to the most recent cohorts. And part of it is a change in timing: in the 2014 to 2018 cohorts, 29\% of first foundings occurred in or before the graduation year, against 21\% to 25\% in earlier decades, and 16\% strictly before graduation against 8\% to 13\%. Whether this reflects the growth of the institution's entrepreneurship ecosystem \citep{guerrero2016,guerrero2020,guerrero2024,gonzaleznucamendi2023}, a wider notion of what counts as founding a company, or better recall of recent events cannot be decided with a retrospective survey. The base rates are in the range reported for Mexican graduates \citep{guerrero2018,gem2025}, with the proviso that definitions of founding differ across studies.

The contamination gradient is a measurement result, not a warning against a particular variable. Competencies recalled as of graduation add 0.04 to the AUC, as do competencies rated today and contacts made at the university whose status is judged today. Career trajectory without current employment status adds 0.11; current status adds a further 0.01; a single item asked only of founders takes the AUC to 0.93. The career tier is genuine life-course information, and a university that follows its alumni could collect it, but it is not available at graduation and it moves the question from prediction to description. The structural tiers are tautological. Of the recalled items, only the competency ratings are collectable at graduation in principle, and their correlation with the same competencies rated today (0.50 to 0.67) shows how much of a retrospective rating is the present speaking. In the terms of \citet{kapoor2023} and \citet{kaufman2012}, every published accuracy for this outcome should state which tier its predictors belong to; several recent studies \citep{schade2023,duplock2026,manogna2025,valenciaarias2026} do not, and the gradient shows what that omission can be worth.

Administrative grades do not change the picture. With graduation GPA and failed credit units linked for 80\% of the sample, the AUC rises by 0.002 on the primary outcome, with an interval that includes zero, and GPA on its own discriminates at 0.55. The association is real and monotone, from 24\% founding in the lowest GPA quintile to 15\% in the highest, and it survives adjustment for cohort, gender, scholarship, family business and school (odds ratio 0.85 per standard deviation). It is also the direction that \citet{colombo2020} report for STEM graduates: good students are not more likely to found. Because 840 respondents founded during or in the year of their studies, the association cannot be separated from the possibility that founding lowered grades rather than low grades preceding founding, so it is reported as a correlate.

Finally, the audit itself is the part of this study that travels. The gradient and the ceiling are specific to one institution, one survey and one country. The procedure that produced them, which is to classify every available variable by the moment its value was fixed and to report performance by tier, applies to any alumni survey or student information system, and it is the step that distinguishes a prediction from a description.

\subsection{Limitations and future research}\label{sec:limitations}
The data come from a voluntary online survey with a response rate of 8.7\% among undergraduate alumni. Respondents match the registry on gender, but engineering graduates and the 2010s and 2020s cohorts are over-represented and the 2000s cohorts under-represented (Table~\ref{tab:representativeness}); the direction of any resulting bias in the founding rate is unknown, and the models are conditional on the respondent population. Older cohorts show signs of survivor selection: two thirds of respondents who graduated in the 1980s report having founded a company at some point, and the model under-predicts for that decade (0.160 predicted against 0.217 observed). Founding is self-reported with no size threshold; the seriousness variants show that stricter definitions give the same or higher discrimination, but they do not replace registry data on firm survival or employment. Founding years are recalled, and recall is rounded: 25\% of reported years end in 0 or 5, and 37\% of those for events three to five years old, which blurs the window boundary. The rise of founding in or before the graduation year in recent cohorts may be partly a change in what respondents count as founding. Of the founders in the analysis cohorts, 753 gave no founding year; counting them as all positive or all negative moves the AUC to 0.662 in both directions, they differ from founders with a year mainly in being more often engineering graduates (largest standardized difference 0.18), and multiple imputation gives 0.672 (0.661 to 0.683) with a fraction of missing information of 9\%. Age at graduation is derived from age reported in 2023 and is accurate to about one year; 52 implausible values were set to missing. The administrative records cover grades and failed credits only, for 80\% of the primary sample and with coverage that depends on cohort; course enrollment and incubator participation were not available, and for the 840 respondents who founded during their studies the grade association may run in either direction. The study concerns a single private institution with a selective intake, and the tuned settings were held fixed across contamination tiers, which is conservative for the contaminated tiers. All results are associational.

Future work should link pre-graduation administrative records that this survey lacks, in particular entrepreneurship coursework and incubator participation \citep{lira2026}, and should measure competencies with an instrument administered during studies rather than recalled afterwards \citep{bergmann2016,kautonen2015}. Replication across institutions with different intakes \citep{guerrero2024,ortegaargiles2022,muscio2024} would show whether the ceiling and its composition are properties of selective universities or of graduate founding in general.

%=====================================================================
\section{Conclusion}\label{sec:conclusion}
%=====================================================================
Using only what a university knew about its students before they graduated, it is possible to identify a group twice as likely as the average alumnus to found a company within five years. The group is defined by gender, family business background, field of study and age at graduation; it is the same group whatever outcome window is used; and it is not changed by grades. The accuracies above this level that appear in the literature come from information that exists only after graduation. For institutions, the result cuts two ways. Their records do carry a signal about founding, and that signal describes who already founds, not whom to support. The timing audit used to establish this is simple, requires no new data, and can be applied to any student or alumni dataset before a prediction is made or reported.

%=====================================================================
% Declarations (Taylor & Francis house headings)
%=====================================================================
\section*{Acknowledgements}
The authors thank the Alumni Office of Tecnol\'ogico de Monterrey for access to the 80th-anniversary survey, the registry distribution tables and the administrative academic records.

\section*{Disclosure statement}
No potential conflict of interest was reported by the author(s).

\section*{Funding}
The authors received no specific funding for this work.

\section*{Ethical approval}
The survey was administered by Tecnol\'ogico de Monterrey for institutional purposes with voluntary participation. This study is a secondary analysis of de-identified data and did not involve contact with participants.

\section*{Informed consent}
Participation in the survey was voluntary; alumni were invited by e-mail and through institutional social-media channels in February and March 2023 and could leave the questionnaire at any point.

\section*{Data availability statement}
The data that support the findings of this study are owned by Tecnol\'ogico de Monterrey and are not publicly available because of privacy and institutional data-protection restrictions. De-identified data may be made available by the institution on reasonable request. The administrative GPA and failed-credit records and the registry distribution tables were provided by the institution's Alumni Office on request and are subject to the same restrictions. All analysis code, the leakage-audit variable dictionary and the scripts that regenerate every table and figure are available at \url{https://github.com/davidethhh/entrep-prediction}.

\section*{Author contributions}
D.N.R.T.: conceptualization, methodology, software, formal analysis, data curation, visualization, writing -- original draft. N.H.G.: supervision, methodology, writing -- review and editing.

\section*{Notes on contributors}
\textit{David Noel Ramos Torres} is a doctoral student at Tecnol\'ogico de Monterrey. His research applies machine learning to institutional data and to quantum kernel methods.

\textit{Neil Hern\'andez Gress} is a research professor at Tecnol\'ogico de Monterrey and supervises the first author's doctoral work.

"""

# ---- apply ----
s = s.replace("Email: david.ramos@tec.mx} and Neil Hern\\'andez Gress\\textsuperscript{a}}", "Email: A01281396@tec.mx} and Neil Hern\\'andez Gress\\textsuperscript{a}\\thanks{Email: ngress@tec.mx}}")
replace_between("\\begin{abstract}", "\\end{abstract}\n", ABSTRACT, keep_end=False)
s = s.replace("\\end{keywords}\n", "\\end{keywords}\n\n" + PIS, 1)
replace_between("\\section{Discussion}\\label{sec:discussion}", "\\bibliographystyle{apacite}", DISCUSSION)
# strip working comments: full-line %% and % TODO/REWRITE/NEW comments, and inline %% ... markers
lines = []
for ln in s.split("\n"):
    st = ln.strip()
    if st.startswith("%%") or st.startswith("% TODO") or st.startswith("%  ") or st.startswith("% NEW") or st.startswith("% REWRITE"):
        continue
    ln = re.sub(r"\s*%%.*$", "", ln)  # inline %% markers (NEW/END NEW/updated/generated)
    lines.append(ln)
s = "\n".join(lines)
s = re.sub(r"\n{3,}", "\n\n", s)
DST.write_text(s, encoding="utf-8")
print("wrote", DST, "| remaining TODO:", s.count("TODO"), "| %% markers:", s.count("%%"))
