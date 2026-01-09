from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, Any

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


@dataclass
class DatacrineSMS:
    flag_conf_threshold: float = 0.90
    cv_folds: int = 5
    random_state: int = 42
    max_features: int = 5000
    ngram_range: tuple = (1, 2)

    audit: Dict[str, Any] = field(default_factory=dict)

    def load_sms_spam_collection(self, path: str) -> pd.DataFrame:
        df = pd.read_csv(
            path,
            sep="\t",
            header=None,
            names=["label", "text"],
            encoding="utf-8",
            on_bad_lines="skip"
        )
        df["label"] = df["label"].astype(str).str.strip().str.lower()
        df["text"] = df["text"].astype(str)

        df["y"] = df["label"].map({"ham": 0, "spam": 1})
        df = df.dropna(subset=["y"]).copy()
        df["y"] = df["y"].astype(int)

        self.audit["dataset"] = {
            "path": path,
            "rows": int(len(df)),
            "label_counts": df["label"].value_counts().to_dict(),
        }
        return df

    def _make_vectorizer(self) -> TfidfVectorizer:
        return TfidfVectorizer(
            lowercase=True,
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=2
        )

    def _make_model(self, which: str):
        which = which.lower()
        if which == "logreg":
            return LogisticRegression(max_iter=2000, class_weight="balanced")
        if which == "rf":
            return RandomForestClassifier(
                n_estimators=300,
                random_state=self.random_state,
                n_jobs=-1,
                class_weight="balanced_subsample"
            )
        raise ValueError("model must be 'logreg' or 'rf'")

    def evaluate_holdout(self, df: pd.DataFrame, model: str = "logreg", test_size: float = 0.2) -> Dict[str, float]:
        X = df["text"].values
        y = df["y"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=self.random_state
        )

        pipe = Pipeline([
            ("tfidf", self._make_vectorizer()),
            ("clf", self._make_model(model)),
        ])

        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        metrics = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "f1": float(f1_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred)),
            "recall": float(recall_score(y_test, pred)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
        }

        self.audit.setdefault("holdout_eval", {})
        self.audit["holdout_eval"][model] = metrics
        return metrics

    def flag_label_noise(self, df: pd.DataFrame) -> pd.DataFrame:
        texts = df["text"].values
        y_true = df["y"].values
        n = len(df)

        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)

        oof_prob_logreg = np.full(n, np.nan, dtype=float)
        oof_prob_rf = np.full(n, np.nan, dtype=float)

        for train_idx, val_idx in skf.split(texts, y_true):
            X_train, X_val = texts[train_idx], texts[val_idx]
            y_train = y_true[train_idx]

            pipe_lr = Pipeline([
                ("tfidf", self._make_vectorizer()),
                ("clf", self._make_model("logreg"))
            ])
            pipe_lr.fit(X_train, y_train)
            oof_prob_logreg[val_idx] = pipe_lr.predict_proba(X_val)[:, 1]

            pipe_rf = Pipeline([
                ("tfidf", self._make_vectorizer()),
                ("clf", self._make_model("rf"))
            ])
            pipe_rf.fit(X_train, y_train)
            oof_prob_rf[val_idx] = pipe_rf.predict_proba(X_val)[:, 1]

        pred_lr = (oof_prob_logreg >= 0.5).astype(int)
        pred_rf = (oof_prob_rf >= 0.5).astype(int)

        conf_lr = np.where(pred_lr == 1, oof_prob_logreg, 1 - oof_prob_logreg)
        conf_rf = np.where(pred_rf == 1, oof_prob_rf, 1 - oof_prob_rf)

        agree = (pred_lr == pred_rf)
        high_conf = (conf_lr >= self.flag_conf_threshold) & (conf_rf >= self.flag_conf_threshold)
        disagree_with_label = (pred_lr != y_true)

        flagged_mask = agree & high_conf & disagree_with_label

        flags = df.loc[flagged_mask, ["label", "text", "y"]].copy()
        flags["oof_pred"] = pred_lr[flagged_mask]
        flags["conf_logreg"] = conf_lr[flagged_mask]
        flags["conf_rf"] = conf_rf[flagged_mask]
        flags["reason"] = "High-confidence model agreement contradicts dataset label (OOF)"

        self.audit["flagging"] = {
            "cv_folds": int(self.cv_folds),
            "threshold": float(self.flag_conf_threshold),
            "flagged_count": int(flagged_mask.sum()),
            "total": int(n),
        }

        return flags.reset_index(drop=False).rename(columns={"index": "row_id"})

    def evaluate_excluding_flags(self, df: pd.DataFrame, flags: pd.DataFrame, model: str = "logreg") -> Dict[str, Any]:
        if flags.empty:
            baseline = self.evaluate_holdout(df, model=model)
            return {"baseline": baseline, "after_exclusion": baseline, "excluded_rows": 0}

        flagged_ids = set(flags["row_id"].tolist())
        kept = df.drop(index=list(flagged_ids)).copy()

        baseline = self.evaluate_holdout(df, model=model)
        after = self.evaluate_holdout(kept, model=model)

        out = {
            "baseline": baseline,
            "after_exclusion": after,
            "excluded_rows": int(len(df) - len(kept)),
            "kept_rows": int(len(kept)),
        }

        self.audit.setdefault("exclusion_eval", {})
        self.audit["exclusion_eval"][model] = out
        return out

    def export_audit_json(self, path: str = "datacrine_audit.json") -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.audit, f, indent=2, ensure_ascii=False)
