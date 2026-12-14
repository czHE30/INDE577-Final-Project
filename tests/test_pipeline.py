"""Tests for ml577.pipeline: equivalence with manual chaining, errors, API."""

from __future__ import annotations

import numpy as np
import pytest

from ml577 import NotFittedError
from ml577.clustering import KMeans
from ml577.decomposition import PCA
from ml577.linear_models import LinearRegression
from ml577.model_selection import cross_val_score
from ml577.neighbors import KNeighborsClassifier
from ml577.pipeline import Pipeline, make_pipeline
from ml577.preprocessing import StandardScaler

RNG = np.random.default_rng(0)
X = RNG.normal(size=(80, 5)) * np.array([1.0, 10.0, 0.1, 5.0, 2.0])
Y_CLF = np.where(X[:, 0] + X[:, 1] / 10 > 0, "yes", "no")
Y_REG = X @ np.array([1.0, 0.2, -3.0, 0.1, 0.5]) + 0.1 * RNG.normal(size=80)
X_TRAIN, X_TEST = X[:60], X[60:]
Y_TRAIN, Y_TEST = Y_CLF[:60], Y_CLF[60:]


def _scaler_pca_knn() -> Pipeline:
    return make_pipeline(StandardScaler(), PCA(2), KNeighborsClassifier(5))


def test_matches_manual_scaler_pca_knn():
    pipe = _scaler_pca_knn().fit(X_TRAIN, Y_TRAIN)

    scaler = StandardScaler().fit(X_TRAIN)
    pca = PCA(2).fit(scaler.transform(X_TRAIN))
    knn = KNeighborsClassifier(5).fit(pca.transform(scaler.transform(X_TRAIN)), Y_TRAIN)
    Z_test = pca.transform(scaler.transform(X_TEST))

    np.testing.assert_array_equal(pipe.predict(X_TEST), knn.predict(Z_test))
    np.testing.assert_array_equal(pipe.predict_proba(X_TEST), knn.predict_proba(Z_test))
    assert pipe.score(X_TEST, Y_TEST) == knn.score(Z_test, Y_TEST)
    np.testing.assert_array_equal(pipe.classes_, knn.classes_)
    assert pipe.predict(X_TEST).dtype.kind == "U"  # string labels are kept


def test_transform_matches_manual_chain():
    pipe = make_pipeline(StandardScaler(), PCA(3)).fit(X)
    manual = PCA(3).fit(StandardScaler().fit_transform(X))
    expected = manual.transform(StandardScaler().fit(X).transform(X))
    np.testing.assert_array_equal(pipe.transform(X), expected)
    np.testing.assert_array_equal(
        make_pipeline(StandardScaler(), PCA(3)).fit_transform(X), expected
    )


def test_regressor_and_unsupervised_final_steps():
    reg = make_pipeline(StandardScaler(), LinearRegression()).fit(X, Y_REG)
    manual = LinearRegression().fit(StandardScaler().fit_transform(X), Y_REG)
    np.testing.assert_allclose(
        reg.predict(X), manual.predict(StandardScaler().fit(X).transform(X))
    )
    assert reg.score(X, Y_REG) == pytest.approx(
        manual.score(StandardScaler().fit(X).transform(X), Y_REG)
    )

    km = make_pipeline(StandardScaler(), KMeans(n_clusters=2, random_state=0)).fit(X)
    assert km.named_steps_["kmeans"].labels_.shape == (80,)


def test_works_inside_cross_val_score():
    # cross_val_score refits the whole pipeline on each fold's training rows.
    scores = cross_val_score(
        lambda: make_pipeline(PCA(2), KNeighborsClassifier(5)),
        X,
        Y_CLF,
        random_state=0,
    )
    assert scores.shape == (5,)
    assert np.all((scores >= 0) & (scores <= 1))


def test_input_estimators_are_not_modified():
    pca, knn = PCA(2), KNeighborsClassifier(5)
    pipe = make_pipeline(pca, knn).fit(X_TRAIN, Y_TRAIN)
    assert not hasattr(pca, "components_")
    assert not hasattr(knn, "classes_")
    assert pipe.named_steps_["pca"] is not pca
    assert pipe.named_steps_["pca"].n_components_ == 2


def test_methods_before_fit_raise_not_fitted():
    pipe = _scaler_pca_knn()
    for method in (pipe.predict, pipe.predict_proba, pipe.transform):
        with pytest.raises(NotFittedError):
            method(X_TEST)
    with pytest.raises(NotFittedError):
        pipe.score(X_TEST, Y_TEST)


@pytest.mark.parametrize(
    ("steps", "error", "match"),
    [
        ([], ValueError, "at least one"),
        ("pca", TypeError, "list of"),
        ([PCA(2)], TypeError, "tuple"),
        ([("pca", PCA(2), "extra")], TypeError, "tuple"),
        ([(1, PCA(2))], TypeError, "non-empty strings"),
        ([("", PCA(2))], TypeError, "non-empty strings"),
        ([("a", PCA(2)), ("a", KNeighborsClassifier(3))], ValueError, "unique"),
        ([("knn", KNeighborsClassifier(3)), ("pca", PCA(2))], TypeError, "transform"),
        ([("pca", PCA(2)), ("final", object())], TypeError, "fit"),
    ],
)
def test_invalid_steps_raise_at_fit(steps, error, match):
    pipe = Pipeline(steps)  # the constructor only stores the steps
    with pytest.raises(error, match=match):
        pipe.fit(X_TRAIN, Y_TRAIN)


def test_invalid_inputs_raise():
    pipe = _scaler_pca_knn()
    bad = X_TRAIN.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        pipe.fit(bad, Y_TRAIN)
    pipe.fit(X_TRAIN, Y_TRAIN)
    with pytest.raises(ValueError, match="features"):
        pipe.predict(X_TEST[:, :3])


def test_missing_method_on_final_step_raises():
    pipe = make_pipeline(StandardScaler(), PCA(2)).fit(X)
    with pytest.raises(AttributeError, match="predict"):
        pipe.predict(X)
    reg = make_pipeline(StandardScaler(), LinearRegression()).fit(X, Y_REG)
    with pytest.raises(AttributeError, match="predict_proba"):
        reg.predict_proba(X)


def test_make_pipeline_names_and_errors():
    pipe = make_pipeline(StandardScaler(), PCA(3), PCA(2), KNeighborsClassifier())
    assert [name for name, _ in pipe.steps] == [
        "standardscaler",
        "pca-1",
        "pca-2",
        "kneighborsclassifier",
    ]
    with pytest.raises(ValueError, match="at least one"):
        make_pipeline()


def test_get_params_set_params_and_copy():
    pipe = _scaler_pca_knn()
    assert set(pipe.get_params()) == {"steps"}
    copy = Pipeline(**pipe.get_params()).fit(X_TRAIN, Y_TRAIN)
    np.testing.assert_array_equal(
        copy.predict(X_TEST), _scaler_pca_knn().fit(X_TRAIN, Y_TRAIN).predict(X_TEST)
    )
    pipe.set_params(steps=[("pca", PCA(1)), ("knn", KNeighborsClassifier(3))])
    pipe.fit(X_TRAIN, Y_TRAIN)
    assert pipe.named_steps_["pca"].n_components_ == 1
    assert pipe.n_features_in_ == 5
    with pytest.raises(ValueError, match="Invalid parameter"):
        pipe.set_params(pca__n_components=2)
