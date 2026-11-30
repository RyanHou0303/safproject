import numpy as np
import pytest

from scripts.fit_placement_tails import fit_model, fit_tail, log_probability, log_survival


@pytest.mark.parametrize("model,params", [
    ("power_law", {"alpha": 2.5}),
    ("exponential", {"beta": .3}),
    ("lognormal", {"mu": 2., "sigma": .8}),
])
def test_probabilities_and_survival_share_the_same_discrete_support(model, params):
    xmin = 3
    x = np.arange(xmin, 20000)
    pmf = np.exp(log_probability(model, x, xmin, params))
    sf = np.exp(log_survival(model, x, xmin, params))
    remainder = np.exp(log_survival(model, x[-1] + 1, xmin, params))

    assert sf[0] == pytest.approx(1)
    assert np.all(np.diff(sf) <= 0)
    np.testing.assert_allclose(pmf[:-1], sf[:-1] - sf[1:], rtol=1e-5, atol=1e-14)
    assert pmf.sum() + remainder == pytest.approx(1, abs=1e-10)


def test_power_law_recovers_known_discrete_exponent():
    sample = np.random.default_rng(4).zipf(2.5, size=200000)
    x, counts = np.unique(sample[sample >= 5], return_counts=True)

    fit = fit_model("power_law", x, counts, 5)

    assert fit["parameters"]["alpha"] == pytest.approx(2.5, abs=.08)
    assert fit["KS"] < .025


def test_rounded_lognormal_recovers_parameters():
    sample = np.rint(np.random.default_rng(8).lognormal(2, .7, size=40000)).astype(int)
    x, counts = np.unique(sample[sample >= 2], return_counts=True)

    fit = fit_model("lognormal", x, counts, 2)

    assert fit["parameters"]["mu"] == pytest.approx(2, abs=.05)
    assert fit["parameters"]["sigma"] == pytest.approx(.7, abs=.05)
    assert not fit["near_power_law_limit"]


def test_all_models_use_same_fixed_tail_and_event_frequencies():
    sample = np.random.default_rng(3).geometric(.25, size=10000) + 3
    x, counts = np.unique(sample, return_counts=True)
    result = fit_tail(x, counts, xmin=4, min_tail=1000)

    assert result["n_tail"] == result["n_positive"] == len(sample)
    assert result["tail_fraction_of_positive"] == 1
    assert result["models"]["exponential"]["parameters"]["beta"] == pytest.approx(
        -np.log(.75), abs=.01)
    assert result["models"]["exponential"]["AIC"] < result["models"]["power_law"]["AIC"]
    for name, fit in result["models"].items():
        expected = counts @ log_probability(name, x, 4, fit["parameters"])
        assert fit["log_likelihood"] == pytest.approx(expected)
        assert 0 <= fit["KS"] <= 1


def test_cutoff_selection_preserves_required_tail_count_and_comparable_support():
    sample = np.random.default_rng(9).zipf(2.5, size=10000)
    x, counts = np.unique(sample, return_counts=True)
    result = fit_tail(x, counts, min_tail=500)

    assert result["n_tail"] == int(counts[x >= result["xmin_steps"]].sum())
    assert all(row["n_tail"] >= 500 for row in result["cutoff_scan"])
    assert result["KS"] == min(row["KS"] for row in result["cutoff_scan"])


@pytest.mark.parametrize("x,counts", [([1, 2], [1.5, 2]), ([2, 1], [5, 5]),
                                      ([0, 1], [5, 5]), ([1, 2], [0, 5])])
def test_invalid_distance_histograms_are_rejected(x, counts):
    with pytest.raises(ValueError):
        fit_tail(x, counts, min_tail=2)


def test_insufficient_tail_is_reported():
    with pytest.raises(ValueError, match="No usable cutoff"):
        fit_tail([1, 2], [5, 5], min_tail=100)


def test_share_weighted_power_law_responds_to_size_and_preserves_weight_units():
    x = np.array([1, 2, 5, 10])
    events = np.array([1, 1, 1, 1])
    shares = np.array([1000, 100, 10, 1])
    event_fit = fit_model("power_law", x, events, 1)
    share_fit = fit_model("power_law", x, shares, 1)
    scaled = fit_model("power_law", x, 10 * shares, 1)

    assert share_fit["parameters"]["alpha"] > event_fit["parameters"]["alpha"]
    assert scaled["parameters"]["alpha"] == pytest.approx(share_fit["parameters"]["alpha"], rel=1e-5)
    assert scaled["KS"] == pytest.approx(share_fit["KS"], abs=1e-6)
    assert scaled["log_likelihood"] == pytest.approx(10 * share_fit["log_likelihood"])


def test_power_law_only_retains_share_mass_in_tail_and_normalization():
    result = fit_tail([1, 2, 5, 10], [1000, 100, 10, 1], xmin=2,
                      min_tail=100, model_names=("power_law",))

    assert set(result["models"]) == {"power_law"}
    assert result["n_positive"] == 1111
    assert result["n_tail"] == 111
    assert result["tail_fraction_of_positive"] == pytest.approx(111 / 1111)
