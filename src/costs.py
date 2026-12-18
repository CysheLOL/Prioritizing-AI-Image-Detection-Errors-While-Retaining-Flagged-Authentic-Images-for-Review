"""Compare queue coverage when opening another image carries a cost."""

import argparse

import numpy as np

from selection import DATASETS, allocate, emit, greedy, independent, load, metrics


SEEDS = range(7300, 7400)
OPENING_COSTS = (0, 0.25, 0.5, 1, 2, 5, 10)


def comparators(data, fixed, quota):
    verdict, ties = data["verdict"], data["tie"]
    score, sign = data["score"], data["sign_score"]
    both = np.ones_like(verdict)
    sign_risk = np.where(verdict, 1 - sign[:, None], sign[:, None])
    risk = np.where(verdict, 1 - score[:, None], score[:, None])
    blended = 0.75 * score + 0.25 * verdict.mean(axis=1)
    by_count = verdict.sum(axis=1) + 0.5 * score
    return {
        "PT": independent(sign_risk, ties, both, fixed, quota),
        "PB": independent(blended, ties, ~verdict, fixed, quota),
        "PC": independent(by_count, ties, ~verdict, fixed, quota),
        "PRD": greedy(risk, ties, both, fixed, quota),
    }


def admit(rows, opened, allowance, cost):
    """Pay in quarter units. After the first skipped opening only revisits can fit."""
    if not len(rows):
        return np.zeros(0, dtype=bool)
    first = np.zeros(len(rows), dtype=bool)
    first[np.unique(rows, return_index=True)[1]] = True
    charges = 4 + cost * (first & ~opened[rows])
    spent = np.cumsum(charges)
    stop = np.searchsorted(spent, allowance, side="right")
    selected = np.arange(len(rows)) < stop
    if stop < len(rows):
        remaining = allowance - (int(spent[stop - 1]) if stop else 0)
        if remaining >= 4:
            seen = opened.copy()
            seen[rows[:stop]] = True
            revisits = np.flatnonzero(seen[rows[stop:]])
            selected[stop + revisits[: remaining // 4]] = True
    return selected


def simulate(dataset):
    data = load(dataset)
    queues = allocate(data)
    fixed = queues["D"] & data["verdict"]
    queues.update(comparators(data, fixed, queues["D"].sum(axis=0)))
    opened = fixed.any(axis=1)
    errors = data["verdict"] != data["synthetic"][:, None]
    hits, covered, _ = metrics(fixed, errors)
    affected = (fixed & errors).any(axis=1)
    reference = queues["PA"]
    scenarios = {}
    candidates = {}
    for rule, queue in queues.items():
        candidates[rule] = np.where(queue & ~fixed)
        main = rule in ("PA", "PD", "Flow")
        for ratio in OPENING_COSTS if main else (1,):
            price = int(4 * ratio)
            budget = 4 * reference.sum() + price * reference.any(axis=1).sum()
            required = 4 * fixed.sum() + price * opened.sum()
            for share in (100, 90) if main else (100,):
                allowance = (budget - required) * share // 100
                scenarios[rule, ratio, share] = (price, required, allowance, [])

    for seed in [None, *SEEDS]:
        keys = None if seed is None else np.random.default_rng(seed).random(fixed.shape)
        for rule, (i, j) in candidates.items():
            if keys is None:
                order = np.lexsort((j, i, data["tie"][i, j], -data["score"][i]))
            else:
                order = np.argsort(keys[i, j], kind="stable")
            rows, cols = i[order], j[order]
            for (method, _, _), (price, _, allowance, records) in scenarios.items():
                if method != rule:
                    continue
                take = admit(rows, opened, allowance, price)
                accepted = rows[take]
                correctable = accepted[errors[accepted, cols[take]]]
                found = affected.copy()
                found[correctable] = True
                images = opened.copy()
                images[accepted] = True
                records.append((fixed.sum() + take.sum(), hits + len(correctable),
                                found.sum(), images.sum()))

    for (rule, ratio, share), (_, required, allowance, records) in scenarios.items():
        priority, random_orders = records[0], np.array(records[1:])
        decisions, findings, coverage, images = random_orders.mean(axis=0)
        low, high = np.percentile(random_orders[:, 2], [2.5, 97.5])
        yield dict(
            dataset=dataset,
            rule=rule,
            opening_cost=ratio,
            residual_budget_pct=share,
            limit=(required + allowance) / 4,
            mean_reviews=decisions,
            mean_errors=findings,
            mean_images_with_errors=coverage,
            mean_images_opened=images,
            coverage_p025=round(low, 3),
            coverage_p975=round(high, 3),
            high_score_coverage=priority[2] if rule in ("PA", "PD", "Flow") else "",
        )


def shuffle(dataset):
    """Reassign review patterns only within identical verdict and mandatory masks."""
    data = load(dataset)
    queues = allocate(data)
    votes = data["verdict"]
    fixed = queues["D"] & votes
    weights = 2 ** np.arange(votes.shape[1])
    strata = votes @ weights + (fixed @ weights) * (2 ** votes.shape[1])
    groups = [np.flatnonzero(strata == value) for value in np.unique(strata)]
    errors = votes != data["synthetic"][:, None]
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = np.empty(len(votes), dtype=int)
        for group in groups:
            perm[group] = rng.permutation(group)
        h, c, u = metrics(queues["PD"][perm], errors)
        yield dict(dataset=dataset, seed=seed, errors=h, images_with_errors=c, images_opened=u)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shuffle", action="store_true", help="Run the matched permutation control")
    compute = shuffle if parser.parse_args().shuffle else simulate
    emit(row for name in DATASETS for row in compute(name))
