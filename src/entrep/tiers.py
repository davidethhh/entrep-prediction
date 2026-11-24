"""Feature tiers for the clean-vs-contaminated contrast (RQ3).
Each tier ADDS raw-export columns to the audited predictors.

Tier T1d is free text (Q50, "How has Tec contributed to your life?"): it is
handled by a fold-internal TF-IDF + logistic score in script 03, never by
one-hot encoding.
"""

TEXT_TIERS = {"T1d_Q50_narrative": "Q50"}


def define_tiers(raw_columns):
    """Manuscript v2 tiers. Each adds raw-export columns to the 15 audited predictors."""
    cols = list(raw_columns)
    q21_grad = [c for c in cols if c.startswith("Q21_")]     # competencies "upon graduation" (recalled in 2023)
    q21_today = [c for c in cols if c.startswith("Q21.1_")]  # competencies today
    q46 = [c for c in cols if c.startswith("Q46#1_")]        # met at Tec, status judged today
    career_no_status = (["Q11#1_1", "Q11#1_2", "Q11.1#1_1", "Q11.1#1_2", "Q19"]
                        + [c for c in cols if c.startswith("Q18_")])   # T2a: trajectory without current status
    status = ["Q9"]                                                   # T2b: current employment status
    return {
        "T0_audited": ([], "15 pre-graduation predictors"),
        "T1a_Q21_at_grad": (q21_grad, "+ competencies rated as of graduation (recalled)"),
        "T1b_Q21_today": (q21_today, "+ competencies rated today"),
        "T1c_Q46_network": (q46, "+ Tec contacts (status judged today)"),
        "T1d_Q50_narrative": ([], "+ free-text score (life contribution)"),
        "T2a_career_trajectory": (career_no_status, "+ career trajectory (without current status)"),
        "T2b_current_status": (status, "+ current employment status (Q9)"),
        "T2_career": (career_no_status + status, "+ career trajectory and current status"),
        "T2_T1b_combined": (career_no_status + status + q21_today, "+ career and today's competencies"),
        "T3_structural": (["Q24"], "+ one founders-only item (tautological)"),
    }
