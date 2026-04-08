"""
Expense Classifier — classifies invoices into expense categories
using an XGBoost / Random Forest model trained on TF-IDF features.

Supports:
  - Training from labelled invoice data
  - Prediction with confidence scores
  - Model persistence (save / load)
"""

import os
import pickle
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
from loguru import logger
import config


class ExpenseClassifier:
    """
    ML-based expense category classifier.
    
    Uses TF-IDF vectorization of invoice text combined with
    vendor names, then classifies via ensemble methods.
    """

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or config.CLASSIFIER_MODEL_PATH
        self.vectorizer = TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self.classifier = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
        )
        self._is_fitted = False
        self._label_map: Dict[int, str] = {}
        self._reverse_label_map: Dict[str, int] = {}

    @staticmethod
    def _build_features_text(invoice: Dict[str, Any]) -> str:
        """
        Combine invoice text fields into a single feature string
        for TF-IDF vectorization.
        """
        parts = []
        if invoice.get("vendor_name"):
            parts.append(f"vendor {invoice['vendor_name']}")
        if invoice.get("raw_text"):
            parts.append(invoice["raw_text"][:500])  # Truncate
        if invoice.get("expense_category"):
            # Don't include the label in features!
            pass
        if invoice.get("total_amount") is not None:
            amt = invoice["total_amount"]
            if amt < 1000:
                parts.append("low_amount")
            elif amt < 10000:
                parts.append("medium_amount")
            elif amt < 100000:
                parts.append("high_amount")
            else:
                parts.append("very_high_amount")
        return " ".join(parts) if parts else ""

    def train(
        self,
        invoices: List[Dict[str, Any]],
        test_size: float = 0.2,
    ) -> Dict[str, Any]:
        """
        Train the classifier on labelled invoice data.
        
        Args:
            invoices: List of invoice dicts with 'expense_category' labels.
            test_size: Fraction of data to hold out for evaluation.
            
        Returns:
            Training metrics dictionary.
        """
        # Filter invoices with labels
        labelled = [
            inv for inv in invoices
            if inv.get("expense_category") and inv.get("expense_category") != "Miscellaneous"
        ]
        # Include Miscellaneous too, but only if we have enough
        misc = [inv for inv in invoices if inv.get("expense_category") == "Miscellaneous"]
        labelled.extend(misc)

        if len(labelled) < 10:
            logger.warning(f"Only {len(labelled)} labelled invoices — need at least 10.")
            return {"error": "Insufficient training data", "count": len(labelled)}

        # Build features and labels
        texts = [self._build_features_text(inv) for inv in labelled]
        categories = [inv["expense_category"] for inv in labelled]

        # Create label mapping
        unique_cats = sorted(set(categories))
        self._label_map = {i: cat for i, cat in enumerate(unique_cats)}
        self._reverse_label_map = {cat: i for i, cat in enumerate(unique_cats)}
        labels = np.array([self._reverse_label_map[cat] for cat in categories])

        # TF-IDF
        X = self.vectorizer.fit_transform(texts)

        # Train / test split — use stratify only if every class has >= 2 samples
        from collections import Counter
        label_counts = Counter(labels)
        min_count = min(label_counts.values())
        use_stratify = min_count >= 2
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=test_size, random_state=42,
            stratify=labels if use_stratify else None,
        )

        # Train
        self.classifier.fit(X_train, y_train)
        self._is_fitted = True

        # Evaluate
        y_pred = self.classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Build target_names only for labels actually present in y_test
        present_labels = sorted(set(y_test) | set(y_pred))
        present_names = [self._label_map[i] for i in present_labels]
        report = classification_report(
            y_test, y_pred,
            labels=present_labels,
            target_names=present_names,
            output_dict=True,
            zero_division=0,
        )

        # Cross-validation — only valid when each class has at least 2 samples
        if min_count >= 2:
            n_cv = min(5, len(unique_cats), min_count)
            n_cv = max(2, n_cv)
            cv_scores = cross_val_score(self.classifier, X, labels, cv=n_cv)
            cv_mean = round(np.mean(cv_scores), 4)
            cv_std = round(np.std(cv_scores), 4)
        else:
            cv_mean = None
            cv_std = None

        metrics = {
            "accuracy": round(accuracy, 4),
            "cv_mean": cv_mean,
            "cv_std": cv_std,
            "n_samples": len(labelled),
            "n_classes": len(unique_cats),
            "classes": unique_cats,
            "classification_report": report,
        }

        if cv_mean is not None:
            logger.info(
                f"Classifier trained — accuracy: {accuracy:.3f}, "
                f"CV: {cv_mean:.3f} ± {cv_std:.3f}"
            )
        else:
            logger.info(
                f"Classifier trained — accuracy: {accuracy:.3f}. "
                "Skipped cross-validation due to sparse class counts."
            )
        return metrics

    def predict(self, invoice_data: Dict[str, Any]) -> Tuple[str, float]:
        """
        Predict expense category for a single invoice.
        
        Args:
            invoice_data: Extracted invoice data.
            
        Returns:
            Tuple of (predicted_category, confidence_score).
        """
        if not self._is_fitted:
            return self._rule_based_classify(invoice_data)

        text = self._build_features_text(invoice_data)
        X = self.vectorizer.transform([text])
        
        proba = self.classifier.predict_proba(X)[0]
        pred_idx = int(np.argmax(proba))
        confidence = float(proba[pred_idx])
        category = self._label_map.get(pred_idx, "Miscellaneous")

        return category, round(confidence, 3)

    def _rule_based_classify(
        self, invoice_data: Dict[str, Any]
    ) -> Tuple[str, float]:
        """
        Fallback rule-based classification when ML model is not trained.
        Uses keyword matching on vendor name and invoice text.
        """
        text = " ".join([
            str(invoice_data.get("vendor_name", "")),
            str(invoice_data.get("raw_text", ""))[:500],
        ]).lower()

        rules = {
            "Travel": ["travel", "airline", "hotel", "flight", "cab", "uber", "ola", "railway", "booking"],
            "Food & Dining": ["food", "restaurant", "cafe", "catering", "swiggy", "zomato", "dining", "meal"],
            "Office Supplies": ["stationery", "office", "supplies", "paper", "printer", "furniture", "desk"],
            "Utilities": ["electricity", "water", "gas", "utility", "power", "electric", "bill"],
            "Software & Subscriptions": ["software", "license", "subscription", "saas", "cloud", "aws", "azure", "hosting"],
            "Professional Services": ["consulting", "legal", "audit", "professional", "advisory", "accounting"],
            "Marketing": ["marketing", "advertising", "campaign", "social media", "promotion", "ads"],
            "Maintenance": ["maintenance", "repair", "amc", "service", "cleaning"],
            "Telecommunications": ["telecom", "phone", "mobile", "internet", "broadband", "airtel", "jio"],
        }

        for category, keywords in rules.items():
            if any(kw in text for kw in keywords):
                return category, 0.65  # Rule-based confidence

        return "Miscellaneous", 0.5

    def save(self, path: Optional[str] = None):
        """Save model and vectorizer to disk."""
        path = path or self.model_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "vectorizer": self.vectorizer,
            "classifier": self.classifier,
            "label_map": self._label_map,
            "reverse_label_map": self._reverse_label_map,
            "is_fitted": self._is_fitted,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info(f"Classifier saved to {path}")

    def load(self, path: Optional[str] = None) -> bool:
        """Load model and vectorizer from disk."""
        path = path or self.model_path
        if not os.path.exists(path):
            logger.warning(f"Model file not found: {path}")
            return False
        try:
            with open(path, "rb") as f:
                state = pickle.load(f)
            self.vectorizer = state["vectorizer"]
            self.classifier = state["classifier"]
            self._label_map = state["label_map"]
            self._reverse_label_map = state["reverse_label_map"]
            self._is_fitted = state["is_fitted"]
            logger.info(f"Classifier loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load classifier: {e}")
            return False
