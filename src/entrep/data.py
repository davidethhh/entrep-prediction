"""Loading the audited dataset and the raw Qualtrics export."""
from pathlib import Path

import pandas as pd

from .config import DATA_AUDITED, DATA_RAW, ID_COL, TARGET


def clean_series(s: pd.Series) -> pd.Series:
    """Strip whitespace; map the export's '-' and empty strings to missing."""
    s = s.astype("object").where(s.notna(), None)
    return s.map(lambda v: None if v is None or str(v).strip() in ("-", "") else str(v).strip())


def load_audited(path=DATA_AUDITED) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Clean_PreGrad")
    assert df[ID_COL].is_unique, "ResponseId not unique - CV independence violated"
    assert df[TARGET].notna().all(), "missing target values"
    assert set(df[TARGET].unique()) <= {0, 1}, "target not binary"
    return df


def load_audit_table(path=DATA_AUDITED) -> pd.DataFrame:
    """The 226-row column classification (PRE, POST_LEAKAGE, ...)."""
    return pd.read_excel(path, sheet_name="Column_Audit")


def load_raw(path=DATA_RAW):
    """Raw Qualtrics export. Row 1 = codes, row 2 = question text,
    row 3 = ImportId. Returns (data, codebook).

    Reading the 30 MB workbook takes ~1 minute, so a pickle cache is kept next
    to it (data/raw/.raw_cache.pkl -- gitignored, never committed) and reused
    while it is newer than the workbook."""
    path = Path(path)
    cache = path.with_name(".raw_cache.pkl")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        data, codebook = pd.read_pickle(cache)
        return data, codebook
    raw = pd.read_excel(path, sheet_name=0, header=None)
    codes = raw.iloc[0].astype(str).tolist()
    codebook = pd.DataFrame({
        "idx": range(len(codes)),
        "code": codes,
        "question_text": raw.iloc[1].astype(str).tolist(),
    })
    data = raw.iloc[3:].copy()
    data.columns = codes
    data = data.reset_index(drop=True)
    pd.to_pickle((data, codebook), cache)
    return data, codebook


def align_raw_to_audited(raw: pd.DataFrame, audited: pd.DataFrame) -> pd.DataFrame:
    """Reorder raw ROWS to match the audited file, keyed on ResponseId.

    Column order is preserved exactly, so column position i in the result is
    still column i of the Qualtrics export -- the same `idx` used in the
    Column_Audit sheet. This matters because the export contains duplicate
    column names (two 'Campus' columns), so columns must be addressed by
    position, not by name, when iterating over all of them.
    """
    ids = pd.Index(raw[ID_COL])
    assert ids.is_unique, "ResponseId not unique in raw export"
    pos = ids.get_indexer(audited[ID_COL])
    missing = (pos == -1).sum()
    assert missing == 0, f"{missing} audited IDs absent from raw export"
    return raw.iloc[pos].reset_index(drop=True)
