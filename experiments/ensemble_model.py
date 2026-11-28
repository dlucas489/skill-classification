"""Partially weighted text models with grouped out-of-fold probability calibration."""

import warnings

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import hstack
from scipy.special import expit, logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from experiments.nested_predictions import make_folds


WEIGHTS = (0., .25, .5, .75, 1.)
CALIBRATIONS = ("raw", "sigmoid", "neighborhood", "repository", "repository_local")


def text_matrices(train, predict):
    """Fit word/bigram features on the full text and character features on titles."""
    matrices = []
    for title_only, options in [
        (False, dict(ngram_range=(1, 2), max_features=16000)),
        (True, dict(analyzer="char_wb", ngram_range=(3, 5), max_features=12000)),
    ]:
        train_text, predict_text = train["issue text"], predict["issue text"]
        if not title_only:
            train_text = train_text + " " + train["issue description"]
            predict_text = predict_text + " " + predict["issue description"]
        vectorizer = TfidfVectorizer(sublinear_tf=True, **options)
        matrices.append((vectorizer.fit_transform(train_text), vectorizer.transform(predict_text)))
    return [normalize(hstack(parts, format="csr")) for parts in zip(*matrices)]


def local_prevalence(similarity, truth, prior):
    """Smoothed skill frequencies among the 15 most similar real training texts."""
    k = min(15, similarity.shape[1])
    nearest = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
    weights = np.take_along_axis(similarity, nearest, axis=1)
    weights = (weights / np.maximum(weights[:, :1], 1e-12)) ** 4
    return ((weights[:, :, None] * truth[nearest]).sum(axis=1) + prior) / (
        weights.sum(axis=1, keepdims=True) + 1
    )


def label_logits(x, query, y, exponents):
    pos = int(y.sum())
    neg = len(y) - pos
    if not pos or not neg:
        return np.full((len(exponents), query.shape[0]), 25. if pos else -25.)
    logits = []
    for power in exponents:
        # Interpolate the balanced class-weight ratio and keep average row weight one.
        ratio = (neg / pos) ** power
        scale = len(y) / (neg + ratio * pos)
        clf = LogisticRegression(C=4, solver="liblinear", dual=True, intercept_scaling=1,
                                 class_weight={0: scale, 1: scale * ratio}, random_state=42,
                                 max_iter=3000)
        clf.fit(x, y)
        logits.append(clf.decision_function(query))
    return np.array(logits)


def base_scores(train, train_repos, predict, predict_repos, skills, exponents, jobs):
    x, query = text_matrices(train, predict)
    truth = train[skills].to_numpy(dtype=np.uint8)
    columns = Parallel(n_jobs=jobs, prefer="threads")(
        delayed(label_logits)(x, query, y, exponents) for y in truth.T
    )
    similarity = (query @ x.T).toarray()
    local = local_prevalence(similarity, truth, truth.mean(axis=0))
    repo_rates = repository_prevalence(truth, train_repos, predict_repos)
    repo_local = local.copy()
    for repo in np.intersect1d(train_repos, predict_repos):
        tr, ev = train_repos == repo, predict_repos == repo
        repo_local[ev] = local_prevalence(similarity[ev][:, tr], truth[tr], repo_rates[ev])
    return np.stack(columns, axis=-1), np.stack([local, repo_rates, repo_local])


def repository_prevalence(truth, training_repos, scoring_repos):
    """Shrink repository rates toward the training-wide rate using 30 pseudo-issues."""
    global_rate = truth.mean(axis=0)
    result = np.tile(global_rate, (len(scoring_repos), 1))
    for repo in np.unique(scoring_repos):
        rows = training_repos == repo
        result[scoring_repos == repo] = (truth[rows].sum(axis=0) + 30*global_rate) / (rows.sum()+30)
    return result


def calibration_features(raw, context, method):
    cols = [raw]
    n_context = {"sigmoid": 0, "neighborhood": 1, "repository": 2, "repository_local": 3}[method]
    for values in context[:n_context]:
        cols.append(logit(np.clip(values, .001, .999)))
    return np.column_stack(cols)


def calibrated_scores(train, train_ids, predict, predict_ids, skills, exponents=WEIGHTS, jobs=1,
                      methods=CALIBRATIONS):
    """Fit calibration on predictions for grouped holdouts *within* the training data."""
    truth = train[skills].to_numpy(dtype=bool)
    # Some original repositories have fewer than three distinct texts in an inner fit.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class in y has only")
        folds = make_folds(train_ids, train)
    oof = np.empty((len(exponents), *truth.shape))
    context_oof = np.empty((3, *truth.shape))
    repos = train_ids["Repo Name"].to_numpy()
    for fold in np.unique(folds):
        held = folds == fold
        oof[:, held], context_oof[:, held] = base_scores(
            train.loc[~held], repos[~held], train.loc[held], repos[held], skills, exponents, jobs)
    raw, context = base_scores(train, repos, predict, predict_ids["Repo Name"].to_numpy(),
                               skills, exponents, jobs)
    result = {}
    for i, power in enumerate(exponents):
        for method in methods:
            scores = expit(raw[i])
            for j, y in enumerate(truth.T):
                positives = int(y.sum())
                negatives = len(y) - positives
                if positives == 0 or negatives == 0:
                    scores[:, j] = float(positives > 0)
                elif method != "raw":
                    if min(positives, negatives) < 10:
                        # Sparse labels fall back to undoing the training log-odds weight shift.
                        scores[:, j] = expit(raw[i, :, j] - power * np.log(negatives / positives))
                    else:
                        features = calibration_features(oof[i, :, j], context_oof[:, :, j], method)
                        calibrator = LogisticRegression(C=1., max_iter=300).fit(features, y)
                        features = calibration_features(raw[i, :, j], context[:, :, j], method)
                        scores[:, j] = calibrator.predict_proba(features)[:, 1]
            result[power, method] = scores
    return result
