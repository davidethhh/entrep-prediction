"""Feature tiers for the clean-vs-contaminated contrast (RQ3).
Each tier ADDS raw-export columns to the audited predictors.

Tier T1d is free text (Q50, "How has Tec contributed to your life?"): it is
handled by a fold-internal TF-IDF + logistic score in script 03, never by
one-hot encoding.
"""

TEXT_TIERS = {"T1d_Q50_narrative": "Q50"}


def define_tiers(raw_columns):
    cols = list(raw_columns)
    q21_grad = [c for c in cols if c.startswith("Q21_")]     # "upon graduation" (recalled)
    q21_today = [c for c in cols if c.startswith("Q21.1_")]  # "up today"
    q46 = [c for c in cols if c.startswith("Q46#1_")]        # met at Tec, status judged today
    career = (["Q9", "Q11#1_1", "Q11#1_2", "Q11.1#1_1", "Q11.1#1_2", "Q19"]
              + [c for c in cols if c.startswith("Q18_")])
    return {
        "T0_audited": ([], "15/16 strictly pre-graduation predictors"),
        "T1a_Q21_at_grad": (q21_grad, "+ competencies rated as of graduation (recalled in 2023)"),
        "T1c_Q46_network": (q46, "+ Tec contacts, status judged today"),
        "T1b_Q21_today": (q21_today, "+ competencies rated today"),
        "T1d_Q50_narrative": ([], "+ free-text score from 'how has Tec contributed to your life'"),
        "T2_career": (career, "+ post-graduation career variables"),
        "T2_T1b_combined": (career + q21_today, "+ career and today's competencies"),
        "T3_structural": (["Q24"], "+ one founders-only item (structural leak)"),
    }
