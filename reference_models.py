"""Competition baselines and the online line-specific modeling experiment."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

CATEGORY_COLUMNS = ["LINE", "PRODUCT_CODE"]
SPECIALIST_LINES = ("T050304", "T050307")


def fit_baseline(x, y, phase):
    """Fit a stage-specific baseline with train-only categorical encoding."""
    sensors = [name for name in x if name.startswith("X_")]
    preprocess = ColumnTransformer([
        ("sensors", SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True), sensors),
        ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         CATEGORY_COLUMNS),
    ])
    if phase == "236055":
        classifier = RandomForestClassifier(random_state=37, n_jobs=2)
    else:
        classifier = DecisionTreeClassifier(random_state=37)
    return make_pipeline(preprocess, classifier).fit(x, y)


def compare_line_specialist(x, y, quality, x_val, regressor, classifier):
    """Compare a quality-threshold model with an override for two online lines."""
    lower = float(quality[y == 0].max())
    upper = float(quality[y == 2].min())
    if lower >= upper:
        raise ValueError("Observed quality ranges yield unordered class boundaries")

    # Fit global feature selection on the training split alone.
    usable = x.loc[:, x.nunique(dropna=True).gt(1) | x.columns.isin(CATEGORY_COLUMNS)]
    regressor.fit(usable, quality)
    estimates = regressor.predict(x_val[usable.columns], thread_count=2)
    threshold_labels = np.select([estimates <= lower, estimates <= upper], [0, 1], default=2)

    inside = x["LINE"].isin(SPECIALIST_LINES)
    if set(x.loc[inside, "LINE"]) != set(SPECIALIST_LINES):
        raise ValueError("Both specialist lines must appear in the training split")
    if y.loc[inside].nunique() < 2:
        raise ValueError("The specialist requires at least two classes in the training split")

    # A feature observed in at least half of either line is eligible for this experiment.
    pair = x.loc[inside].drop(columns=CATEGORY_COLUMNS)
    observed = pair.notna().groupby(x.loc[inside, "LINE"]).mean()
    selected = pair.columns[observed.max().ge(0.5) & pair.nunique(dropna=True).gt(1)]
    if selected.empty:
        raise ValueError("The specialist has no usable features after selection")
    classifier.fit(pair[selected], y.loc[inside])
    hybrid_labels = threshold_labels.copy()
    val_inside = x_val["LINE"].isin(SPECIALIST_LINES).to_numpy()
    if val_inside.any():
        hybrid_labels[val_inside] = classifier.predict(
            x_val.loc[val_inside, selected], thread_count=2
        ).ravel()
    return threshold_labels, hybrid_labels, {
        "lines": list(SPECIALIST_LINES),
        "quality_cutoffs": [lower, upper],
        "specialist_features": len(selected),
        "validation_rows": int(val_inside.sum()),
    }
