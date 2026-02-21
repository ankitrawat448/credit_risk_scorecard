import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)

_EPS      = 1e-6   # smoothing — prevents log(0)
_RARE_PCT = 0.01   # categories below this frequency → grouped as "Other"
_ID_COLS  = {"SK_ID_CURR"}


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Cleaning
# ─────────────────────────────────────────────────────────────────────────────

def clean(df: pd.DataFrame,
          target: str = "TARGET",
          missing_thresh: float = 0.45) -> pd.DataFrame:
    
    df = df.copy()

    # Drop IDs
    drop_ids = [c for c in df.columns if c in _ID_COLS]
    df.drop(columns=drop_ids, inplace=True)

    # Drop high-missing (skip the target column)
    feat_cols    = [c for c in df.columns if c != target]
    missing_frac = df[feat_cols].isnull().mean()
    drop_miss    = missing_frac[missing_frac > missing_thresh].index.tolist()
    if drop_miss:
        log.info("Dropping %d high-missing columns (>%.0f%%): %s ...",
                 len(drop_miss), missing_thresh * 100, drop_miss[:5])
        df.drop(columns=drop_miss, inplace=True)

    # Encode Y/N flags
    for col in df.select_dtypes("object").columns:
        if col == target:
            continue
        unique_vals = set(df[col].dropna().unique())
        if unique_vals <= {"Y", "N"}:
            df[col] = (df[col] == "Y").astype(float)

    log.info("Clean done: %d rows × %d cols (incl. target)", *df.shape)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Single-feature WoE Binner
# ─────────────────────────────────────────────────────────────────────────────

class WoEBinner:
    
    def __init__(self, max_bins: int = 10, min_bin_events: int = 5):
        self.max_bins       = max_bins
        self.min_bin_events = min_bin_events

        # Fitted attributes
        self.is_categorical_: bool             = False
        self.cuts_: Optional[np.ndarray]       = None   # continuous cut-points
        self.rare_cats_: set                   = set()  # collapsed categories
        self.woe_map_: dict                    = {}     # label → WoE
        self.missing_woe_: float               = 0.0
        self.iv_: float                        = 0.0
        self._fill_value: float                = 0.0   # median for transform
        self.bin_stats_: pd.DataFrame          = pd.DataFrame()

    @staticmethod
    def _compute_stats(bin_labels: pd.Series, y: pd.Series,
                       total_ev: int, total_nev: int) -> pd.DataFrame:
        frame = pd.DataFrame({"bin": bin_labels, "y": y})
        grp = (
            frame.groupby("bin", observed=False)["y"]
            .agg(events="sum", total="count")
            .reset_index()
        )
        grp["nonevents"]  = grp["total"] - grp["events"]
        grp["dist_ev"]    = (grp["events"]    / total_ev ).clip(lower=_EPS)
        grp["dist_nev"]   = (grp["nonevents"] / total_nev).clip(lower=_EPS)
        grp["woe"]        = np.log(grp["dist_ev"] / grp["dist_nev"])
        grp["iv_bin"]     = (grp["dist_ev"] - grp["dist_nev"]) * grp["woe"]
        return grp

    def _label_continuous(self, x: pd.Series) -> pd.Series:
        edges = np.concatenate([[-np.inf], self.cuts_, [np.inf]])
        return pd.cut(x, bins=edges, include_lowest=True).astype(str)

    # ── Fit ───────────────────────────────────────────────────────────────

    def fit(self, x: pd.Series, y: pd.Series) -> "WoEBinner":
        total_ev  = max(int(y.sum()), 1)
        total_nev = max(int((1 - y).sum()), 1)

        # Handle missing separately
        miss_mask = x.isnull()
        if miss_mask.any():
            y_m = y[miss_mask]
            ev_r  = max(float(y_m.sum())   / total_ev,  _EPS)
            nev_r = max(float((1-y_m).sum()) / total_nev, _EPS)
            self.missing_woe_ = float(np.log(ev_r / nev_r))
            x, y = x[~miss_mask].copy(), y[~miss_mask].copy()

        if x.empty:
            return self

        is_cat = (x.dtype == object) or (x.nunique() <= 10)
        self.is_categorical_ = is_cat

        if is_cat:
            self._fit_categorical(x, y, total_ev, total_nev)
        else:
            self._fill_value = float(x.median())
            self._fit_continuous(x, y, total_ev, total_nev)

        return self

    def _fit_categorical(self, x, y, total_ev, total_nev):
        freq = x.value_counts(normalize=True)
        self.rare_cats_ = set(freq[freq < _RARE_PCT].index.astype(str))
        x2 = x.astype(str).apply(
            lambda v: "Other" if v in self.rare_cats_ else v
        )
        stats = self._compute_stats(x2, y, total_ev, total_nev)
        self.woe_map_   = dict(zip(stats["bin"].astype(str), stats["woe"]))
        self.iv_        = float(stats["iv_bin"].sum())
        self.bin_stats_ = stats

    def _fit_continuous(self, x, y, total_ev, total_nev):
        # Initial equal-frequency cuts
        pcts       = np.linspace(0, 100, self.max_bins + 1)[1:-1]
        self.cuts_ = np.unique(np.percentile(x, pcts))

        if len(self.cuts_) == 0:
            # All values identical
            labels = pd.Series(["all"] * len(x), index=x.index)
            stats  = self._compute_stats(labels, y, total_ev, total_nev)
        else:
            labels = self._label_continuous(x)
            stats  = self._compute_stats(labels, y, total_ev, total_nev)
            # Merge bins that are too small
            stats  = self._merge_small_bins(stats, x, y, total_ev, total_nev)

        self.woe_map_   = dict(zip(stats["bin"].astype(str), stats["woe"]))
        self.iv_        = float(stats["iv_bin"].sum())
        self.bin_stats_ = stats

    def _merge_small_bins(self, stats, x, y, total_ev, total_nev):
        for _ in range(self.max_bins):
            if len(self.cuts_) == 0 or len(stats) <= 2:
                break
            if stats["events"].min() >= self.min_bin_events:
                break
            # Remove the cut-point that borders the smallest bin
            min_idx = stats["events"].idxmin()
            # Remove first interior cut to merge; iterate until condition met
            self.cuts_ = self.cuts_[1:] if len(self.cuts_) > 1 else np.array([])
            if len(self.cuts_) == 0:
                labels = pd.Series(["all"] * len(x), index=x.index)
            else:
                labels = self._label_continuous(x)
            stats = self._compute_stats(labels, y, total_ev, total_nev)
        return stats

    # ── Transform ─────────────────────────────────────────────────────────

    def transform(self, x: pd.Series) -> pd.Series:
        miss_mask = x.isnull()
        result    = pd.Series(0.0, index=x.index)

        if self.is_categorical_:
            x2 = x.fillna("__MISSING__").astype(str)
            x2 = x2.apply(lambda v: "Other" if v in self.rare_cats_ else v)
            result = x2.map(self.woe_map_).fillna(0.0)
        else:
            x2 = x.fillna(self._fill_value)
            if self.cuts_ is None or len(self.cuts_) == 0:
                result[:] = self.woe_map_.get("all", 0.0)
            else:
                labels = self._label_continuous(x2)
                result = labels.map(self.woe_map_).fillna(0.0)

        result[miss_mask] = self.missing_woe_
        return result.astype(float)


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — WoE Pipeline (all features)
# ─────────────────────────────────────────────────────────────────────────────

class WoEPipeline:
    def __init__(self, iv_threshold: float = 0.02,
                 max_bins: int = 10, min_bin_events: int = 5):
        self.iv_threshold   = iv_threshold
        self.max_bins       = max_bins
        self.min_bin_events = min_bin_events

        self.binners_: dict[str, WoEBinner] = {}
        self.selected_: list[str]           = []   # raw feature names that pass IV
        self.woe_feature_names_: list[str]  = []   # selected + "_woe" suffix
        self.iv_table_: pd.DataFrame        = pd.DataFrame()

    # ── Fit ───────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame, target: str = "TARGET") -> "WoEPipeline":
        feat_cols = [c for c in df.columns if c != target]
        y         = df[target].astype(int)
        iv_rows   = []

        log.info("Fitting WoE bins for %d features ...", len(feat_cols))
        for col in feat_cols:
            try:
                b = WoEBinner(self.max_bins, self.min_bin_events)
                b.fit(df[col], y)
                self.binners_[col] = b
                iv_rows.append({"feature": col, "iv": round(b.iv_, 6)})
            except Exception as exc:
                log.warning("  Skipped '%s': %s", col, exc)

        self.iv_table_ = (
            pd.DataFrame(iv_rows)
            .sort_values("iv", ascending=False)
            .reset_index(drop=True)
        )
        self.selected_ = (
            self.iv_table_
            .loc[self.iv_table_["iv"] >= self.iv_threshold, "feature"]
            .tolist()
        )
        self.woe_feature_names_ = [f + "_woe" for f in self.selected_]

        log.info("IV selection: kept %d / %d features (threshold=%.3f)",
                 len(self.selected_), len(feat_cols), self.iv_threshold)
        return self

    # ── Transform ─────────────────────────────────────────────────────────

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col in self.selected_:
            binner = self.binners_.get(col)
            if binner is None:
                out[col + "_woe"] = np.zeros(len(df))
                continue
            try:
                out[col + "_woe"] = binner.transform(df[col]).values
            except Exception as exc:
                log.warning("Transform error for '%s': %s", col, exc)
                out[col + "_woe"] = np.zeros(len(df))
        return pd.DataFrame(out, index=df.index)

    def fit_transform(self, df: pd.DataFrame,
                      target: str = "TARGET") -> pd.DataFrame:
        self.fit(df, target)
        return self.transform(df)

    def get_iv_table(self) -> pd.DataFrame:
        return self.iv_table_.copy()