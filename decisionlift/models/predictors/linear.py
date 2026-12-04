"""Regularised linear / logistic regression baseline (CPU)."""

from __future__ import annotations

from decisionlift.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = encoder.numeric_ or (
        [] if encoder.categorical_ else ["__constant_no_non_text_features__"]
    )
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler()),
                numeric,
            ),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), encoder.categorical_),
        ]
    )
    estimator = (
        LogisticRegression(random_state=seed, **params)
        if classification
        else LinearRegression(**params)
    )
    return make_pipeline(preprocessor, estimator)


PREDICTOR = PredictorPlugin(
    name="linear",
    family="main",
    categories="strings",
    cpu_only=True,
    order=6,
    builder=build,
)
