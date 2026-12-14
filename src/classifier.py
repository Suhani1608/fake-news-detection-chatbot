from pathlib import Path
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "tfidf_logreg_classifier.pkl"


def build_pipeline() -> Pipeline:
    """Create a fast baseline TF-IDF + Logistic Regression text classifier."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=10000,
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def train_and_evaluate(
    texts: list[str],
    labels: list[str],
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict:
    """Train the classifier, print evaluation metrics, and save the pipeline."""
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    out_path = Path(model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(pipeline, f)

    return {
        "model_path": str(out_path),
        "macro_f1": report["macro avg"]["f1-score"],
        "accuracy": report["accuracy"],
    }


def load_classifier(model_path: Path | str = DEFAULT_MODEL_PATH) -> Pipeline | None:
    """Load a saved classifier pipeline if available."""
    path = Path(model_path)
    if not path.exists():
        return None
    with path.open("rb") as f:
        return pickle.load(f)


def predict_claim(text: str, pipeline: Pipeline | None = None) -> dict:
    """Predict whether a headline or claim leans REAL or FAKE."""
    if not text or not text.strip():
        return {
            "label": "UNKNOWN",
            "confidence": 0.0,
            "note": "No text provided to analyze.",
        }

    if pipeline is None:
        return {
            "label": "UNSCORED",
            "confidence": 0.0,
            "note": "Classifier model not trained yet; using news archive evidence only.",
        }

    probs = pipeline.predict_proba([text])[0]
    classes = list(pipeline.classes_)
    best_idx = int(probs.argmax())
    label = str(classes[best_idx])
    confidence = float(probs[best_idx])

    return {
        "label": label,
        "confidence": round(confidence * 100, 1),
        "note": (
            "Linguistic pattern score only—cross-check against recent and archived "
            "news reports before treating a claim as verified."
        ),
    }


if __name__ == "__main__":
    # Small smoke-test dataset just to verify the pipeline end-to-end
    sample_texts = [
        "NASA releases new telescope data confirming composition of distant exoplanet.",
        "Central bank holds interest rates steady after quarterly inflation report.",
        "Parliament passes updated renewable energy grid regulations following committee vote.",
        "Meteorological agency issues coastal storm advisory for northern districts.",
        "SHOCKING SECRET CURE doctors hide to keep you sick forever—share now!!!",
        "UNCOVERED: Secret cabal controls every election worldwide with hidden satellite!",
        "Miracle drink melts 30 pounds in 3 days with zero exercise—big pharma panics!",
        "Exposed: Government admits moon landing was filmed in an underground bunker!",
    ]
    sample_labels = [
        "REAL",
        "REAL",
        "REAL",
        "REAL",
        "FAKE",
        "FAKE",
        "FAKE",
        "FAKE",
    ]

    metrics = train_and_evaluate(sample_texts, sample_labels)
    print(f"Saved model to: {metrics['model_path']} (accuracy={metrics['accuracy']:.2f})")

    loaded = load_classifier()
    test_headline = "Scientists publish peer-reviewed study on solar panel efficiency"
    print("Test prediction:", predict_claim(test_headline, loaded))