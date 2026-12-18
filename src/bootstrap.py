"""Paired source bootstrap for error yield and image coverage."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from selection import DATASETS, allocate, emit, load, metrics


DRAWS = 2000
SEED = 7318


def start_worker(dataset):
    global sample_pool
    sample_pool = load(dataset)


def draw(seed):
    n = len(sample_pool["score"])
    indices = np.sort(np.random.default_rng(seed).integers(n, size=n))
    sample = {key: array[indices] for key, array in sample_pool.items()}
    queues = allocate(sample)
    errors = sample["verdict"] != sample["synthetic"][:, None]
    return [metrics(queues[rule], errors)[:2] for rule in ("PA", "PD", "Flow")]


def resample(dataset, workers):
    seeds = np.random.SeedSequence(SEED).spawn(DRAWS)
    with ProcessPoolExecutor(workers, initializer=start_worker, initargs=(dataset,)) as pool:
        return np.array(list(pool.map(draw, seeds, chunksize=5)))


def intervals(dataset, draws):
    n = len(load(dataset)["score"])
    methods = ("PA", "PD", "Flow")
    for a, b in ((1, 0), (2, 1), (2, 0)):
        delta = draws[:, a, :] - draws[:, b, :]
        for j, metric in enumerate(("errors", "images")):
            low, high = np.percentile(delta[:, j], [2.5, 97.5])
            yield dict(
                dataset=dataset,
                method=methods[a],
                reference=methods[b],
                metric=metric,
                draws=len(draws),
                lower_count=round(low, 4),
                upper_count=round(high, 4),
                lower_per_100=round(100 * low / n, 6),
                upper_per_100=round(100 * high / n, 6),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    emit(row for name in DATASETS for row in intervals(name, resample(name, args.workers)))
