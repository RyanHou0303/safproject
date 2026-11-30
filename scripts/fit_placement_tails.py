#!/usr/bin/env python3
"""Event- or share-weighted discrete tail MLE; no book replay.

    .venv/bin/python scripts/fit_placement_tails.py --date 2026-10-27
"""

import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_ndtr, zeta

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("power_law", "exponential", "lognormal")


def log_survival(model, x, xmin, params):
    """log P(X >= x | X >= xmin), on an integer price grid."""
    if model == "power_law":
        alpha = params["alpha"]
        return np.log(zeta(alpha, x)) - np.log(zeta(alpha, xmin))
    if model == "exponential":
        return -params["beta"] * (np.asarray(x) - xmin)
    mu, sigma = params["mu"], params["sigma"]
    # Rounded lognormal: integer x represents continuous [x-.5, x+.5).
    return (log_ndtr((mu - np.log(np.asarray(x) - .5)) / sigma)
            - log_ndtr((mu - np.log(xmin - .5)) / sigma))


def log_probability(model, x, xmin, params):
    if model == "power_law":
        return -params["alpha"] * np.log(x) - np.log(zeta(params["alpha"], xmin))
    if model == "exponential":
        beta = params["beta"]
        return np.log(-np.expm1(-beta)) - beta * (x - xmin)
    lo = log_survival(model, x, xmin, params)
    hi = log_survival(model, x + 1, xmin, params)
    with np.errstate(divide="ignore", invalid="ignore"):
        return lo + np.log(-np.expm1(np.minimum(hi - lo, 0)))


def fit_model(model, x, counts, xmin):
    """Weighted log likelihood; counts contain events or cumulative add sizes."""
    n = int(counts.sum())
    boundary = False
    if model == "power_law":
        upper = min(1000, 500 / np.log(max(2, xmin)))  # keep zeta representable
        def objective(alpha):
            return alpha * float(counts @ np.log(x)) + n * np.log(zeta(alpha, xmin))
        opt = minimize_scalar(objective, bounds=(1.000001, upper), method="bounded")
        params = {"alpha": float(opt.x)}
        boundary = opt.x < 1.0001 or opt.x > upper - .001
    elif model == "exponential":
        mean_excess = float(counts @ (x - xmin)) / n
        if mean_excess <= 0:
            raise ValueError("A tail needs at least two distinct distances")
        params = {"beta": float(np.log1p(1 / mean_excess))}
        opt = None
    else:
        logs = np.log(x)
        mean = float(counts @ logs) / n
        std = max(.1, float(np.sqrt(counts @ (logs - mean)**2 / n)))
        base = np.log(xmin - .5)
        bounds = [(-100, 200), (-4, 5)]

        def parameters(theta):
            sigma = float(np.exp(theta[1]))
            return {"mu": float(base - theta[0] * sigma**2), "sigma": sigma}

        def objective(theta):
            likelihood = log_probability(model, x, xmin, parameters(theta))
            return -float(counts @ likelihood) if np.isfinite(likelihood).all() else 1e100

        slope = 1 / max(.001, mean - base)
        starts = [(np.clip((base - mean) / std**2, -99, 199), np.log(std)),
                  (slope, np.log(2)), (slope, np.log(20)), (slope, np.log(100))]
        candidates = [minimize(objective, start, method="L-BFGS-B", bounds=bounds)
                      for start in starts]
        converged = [candidate for candidate in candidates if candidate.success]
        opt = min(converged or candidates, key=lambda candidate: candidate.fun)
        params = parameters(opt.x)
        boundary = any(min(abs(v - lo), abs(v - hi)) < .001
                       for v, (lo, hi) in zip(opt.x, bounds, strict=True))
    logp = log_probability(model, x, xmin, params)
    if not np.isfinite(logp).all() or (opt is not None and not opt.success):
        raise ValueError(f"{model} optimization failed")
    # Check both sides of empirical jumps, including gaps in integer support.
    empirical = np.cumsum(counts[::-1])[::-1] / n
    sf = np.exp(log_survival(model, x, xmin, params))
    sf_next = np.exp(log_survival(model, x + 1, xmin, params))
    ks = float(max(np.max(abs(empirical - sf)),
                   np.max(abs(empirical - counts / n - sf_next))))
    ll = float(counts @ logp)
    return {"parameters": params, "log_likelihood": ll, "AIC": 2 * len(params) - 2 * ll,
            "KS": ks, "numerical_boundary": bool(boundary),
            "near_power_law_limit": bool(model == "lognormal"
                and .5 * (np.ptp(np.log(x)) / params["sigma"])**2 < .01)}


def fit_tail(x, counts, *, min_tail=1000, xmin=None, model_names=MODELS):
    """Select cutoff by power-law KS; compare all models on that same tail."""
    x, counts = np.asarray(x), np.asarray(counts)
    if not np.issubdtype(x.dtype, np.integer) or not np.issubdtype(counts.dtype, np.integer):
        raise ValueError("Distances and histogram weights must be integers")
    if (x.ndim != 1 or x.shape != counts.shape or len(x) < 2
            or np.any(x <= 0) or np.any(np.diff(x) <= 0) or np.any(counts <= 0)):
        raise ValueError("Need sorted distinct positive integer distances and positive counts")
    if min_tail < 2:
        raise ValueError("min_tail must be at least 2")
    if xmin is not None and (xmin < 1 or int(xmin) != xmin):
        raise ValueError("xmin must be a positive integer price step")
    candidates = x if xmin is None else [xmin]
    scan = []
    for cutoff in candidates:
        mask = x >= cutoff
        n = int(counts[mask].sum())
        if n < min_tail or mask.sum() < 2:
            continue
        fit = fit_model("power_law", x[mask], counts[mask], int(cutoff))
        if not fit["numerical_boundary"]:
            scan.append({"xmin_steps": int(cutoff), "n_tail": n,
                         "alpha": fit["parameters"]["alpha"], "KS": fit["KS"]})
    if not scan:
        raise ValueError("No usable cutoff; lower min-tail or provide more observations")
    best = min(scan, key=lambda row: (row["KS"], row["xmin_steps"]))
    cutoff = best["xmin_steps"]
    mask = x >= cutoff
    models = {name: fit_model(name, x[mask], counts[mask], cutoff) for name in model_names}
    minimum = min(fit["AIC"] for fit in models.values())
    for fit in models.values():
        fit["delta_AIC"] = fit["AIC"] - minimum
        fit["log_likelihood_ratio_vs_power_law"] = (
            fit["log_likelihood"] - models["power_law"]["log_likelihood"])
    return {**best, "n_positive": int(counts.sum()),
            "tail_fraction_of_positive": best["n_tail"] / int(counts.sum()),
            "models": models, "cutoff_scan": scan}


def plot_fits(data, results, output, price_step, title, *, weighting="events"):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "saf-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5),
                             squeeze=False, layout="constrained")
    styles = {
        "power_law": {"color": "#0072b2", "lw": 2.8, "zorder": 3},
        "exponential": {"color": "#d76b36", "lw": 1.5, "ls": "-.", "zorder": 2},
        "lognormal": {"color": "#7546a0", "lw": 1.5, "ls": "--", "zorder": 4},
    }
    shares = weighting == "shares"
    fig.suptitle(f"{title} | {'Share' if shares else 'Event'}-weighted placement tail MLE\n"
                 f"CCDF scaled to all positive-distance {'added shares' if shares else 'additions'}")
    for ax, (name, result) in zip(axes.flat, results.items(), strict=True):
        x, counts = data[name]
        xmin = result["xmin_steps"]
        mask = x >= xmin
        # Share plots retain the full observed distribution, even for a high cutoff.
        observed = np.ones(len(x), dtype=bool) if shares else mask
        tail = x[observed]
        empirical = np.cumsum(counts[observed][::-1])[::-1] / counts.sum()
        ax.loglog(tail * price_step, empirical, ".-", color="black", ms=3, label="Observed")
        grid = np.unique(np.rint(np.geomspace(xmin, x.max(), 400)).astype(np.int64))
        for model, fit in result["models"].items():
            sf = np.exp(log_survival(model, grid, xmin, fit["parameters"]))
            label = f"{model}: KS={fit['KS']:.3f}"
            if model == "power_law":
                label += f", alpha={fit['parameters']['alpha']:.3f}"
            ax.loglog(grid * price_step, sf * result["tail_fraction_of_positive"],
                      **styles[model], label=label)
        ax.axvline(xmin * price_step, color="gray", ls=":")
        ax.set_ylim(.5 / counts.sum(), 1.05 if shares else min(1.05, 1.1 * result["tail_fraction_of_positive"]))
        ax.set(title=f"{name} | xmin=${xmin * price_step:g}\n"
                     f"tail {'shares' if shares else 'n'}={result['n_tail']:,} ({result['tail_fraction_of_positive']:.2%} of positive)",
               xlabel="Placement distance (USD)",
               ylabel=("Share-weighted " if shares else "") + "P(D >= distance | D > 0)")
        ax.grid(alpha=.15)
        ax.legend(fontsize=8)
    fig.savefig(output / "tail_fit.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="2026-10-27")
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--weighting", choices=("events", "shares"), default="events")
    parser.add_argument("--power-law-only", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--groups", nargs="+", default=["bid_add", "ask_add"])
    parser.add_argument("--price-step", type=Decimal, default=Decimal("0.01"),
                        help="USD measurement grid, not an inferred regulatory tick")
    parser.add_argument("--xmin", type=Decimal, help="Optional fixed tail cutoff in USD")
    parser.add_argument("--min-tail", type=int, default=1000,
                        help="Minimum tail histogram weight, in events or added shares")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    directory = ROOT / "artifacts/placement" / f"{args.symbol}_{args.date}"
    if args.weighting == "shares":
        directory /= "shares"
    path = args.input or directory / "distance_histogram.json"
    payload = json.loads(path.read_text())
    if payload.get("weighting", "events") != args.weighting:
        parser.error("Histogram weighting does not match --weighting")
    step = args.price_step * payload["price_scale"]
    if not step.is_finite() or step <= 0 or step != step.to_integral_value():
        parser.error("price-step must be positive and exactly representable")
    xmin = None
    if args.xmin is not None:
        units = args.xmin / args.price_step
        if not units.is_finite() or units < 1 or units != units.to_integral_value():
            parser.error("xmin must be a positive multiple of price-step")
        xmin = int(units)
    data, results = {}, {}
    for name in args.groups:
        histogram = payload["groups"][name]
        if any(type(n) is not int or n < 0 for n in histogram.values()):
            parser.error("Histogram weights must be nonnegative integers")
        rows = sorted((int(d), n) for d, n in histogram.items() if int(d) > 0 and n > 0)
        if any(d % int(step) for d, _ in rows):
            parser.error(f"{name}: distances do not align with price-step; no rounding applied")
        x = np.array([d // int(step) for d, _ in rows], dtype=np.int64)
        counts = np.array([n for _, n in rows], dtype=np.int64)
        data[name] = x, counts
        models = ("power_law",) if args.power_law_only else MODELS
        results[name] = fit_tail(x, counts, min_tail=args.min_tail, xmin=xmin, model_names=models)
        results[name]["xmin_USD"] = results[name]["xmin_steps"] * float(args.price_step)
        print(name, "xmin_USD=", results[name]["xmin_USD"],
              "n_tail=", results[name]["n_tail"], flush=True)
        for model, fit in results[name]["models"].items():
            print(f"  {model}: parameters={fit['parameters']}, KS={fit['KS']:.4f}, "
                  f"delta_AIC={fit['delta_AIC']:.2f}, boundary={fit['numerical_boundary']}, "
                  f"near_power_law_limit={fit['near_power_law_limit']}")
    output = args.output_dir or path.parent
    output.mkdir(parents=True, exist_ok=True)
    report = {"input": path.name, "weight_unit": args.weighting,
              "weighting": ("Share-weighted log likelihood: sum(add_size * log P(distance)); shares within an order are not independent observations"
                            if args.weighting == "shares" else "One observation per classified addition; no share weighting"),
              "price_step_USD": str(args.price_step), "minimum_tail_weight": args.min_tail,
              "cutoff_method": "Fixed cutoff" if xmin is not None else "Minimum power-law KS over observed cutoffs meeting minimum-tail count",
              "parameter_bounds": "Power-law alpha in (1.000001, min(1000,500/log(max(2,xmin)))); cutoff search excludes boundary optima. Rounded lognormal uses mu=log(xmin-.5)-a*sigma^2 with a=[-100,200], log(sigma)=[-4,5]. Boundary fits require further investigation; a truncated lognormal can approach a power-law limit.",
              "near_power_law_limit_flag": "For lognormal, log-density quadratic variation 0.5*(log(max(x)/min(x))/sigma)^2 < 0.01 across observed tail; a shape/identifiability diagnostic, not a significance test.",
              "interpretation": "Same-sample descriptive comparison conditional on the chosen cutoff. No bootstrap goodness-of-fit p-values, dependence correction, confidence intervals, or held-out test. Lowest AIC does not establish that any model fits adequately. Price step is a measurement unit, not verified venue tick size.",
              "groups": results}
    (output / "tail_fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_fits(data, results, output, float(args.price_step), f"{args.symbol} | {args.date}",
              weighting=args.weighting)
    print("Output:", output.resolve())


if __name__ == "__main__":
    main()
