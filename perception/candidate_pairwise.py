"""Fit a within-frame preference when one frozen candidate hits a target and another misses."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from perception.candidate_ranking import FEATURES, rank_indices

PAIR_RULES = ("pairwise", "conservative_pairwise")
MIN_MARGIN = float(np.log(3.))


def fit_preferences(frames, scaling):
    mean, scale = np.asarray(scaling["mean"]), np.asarray(scaling["scale"])
    pairs = []
    for frame in frames:
        if len(frame["features"]) < 2:
            continue
        x = (np.asarray(frame["features"])-mean)/scale
        hits = np.max([t["ious"] for t in frame["targets"]], axis=0) >= .5
        pairs.extend(pos-neg for pos in x[hits] for neg in x[~hits])
    if not pairs:
        raise ValueError("No training comparisons with opposite localization outcomes")
    d = np.stack(pairs)
    def loss(w):
        scores = d @ w
        return np.logaddexp(0., -scores).mean()+.025*(w@w), .05*w - (expit(-scores) @ d)/len(d)
    sol = minimize(loss, np.zeros(len(FEATURES)), method="L-BFGS-B", jac=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    return {"features":list(FEATURES),"mean":mean.tolist(),"scale":scale.tolist(),"coef":sol.x.tolist(),
            "lambda":.05,"train_pairs":len(d),"intercept":0.}


def candidate_order(features, rule, model):
    if rule not in PAIR_RULES:
        return rank_indices(features, rule, model)
    order = rank_indices(features, "quality", model)
    if rule == "conservative_pairwise" and order and order[0] != 0:
        delta = (np.asarray(features[order[0]])-features[0])/model["scale"]
        if features[0][2] >= .5 or delta @ model["coef"] < MIN_MARGIN:
            return list(range(len(order)))
    return order
