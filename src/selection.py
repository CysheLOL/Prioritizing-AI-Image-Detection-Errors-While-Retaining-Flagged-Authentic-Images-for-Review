"""Select image and detector pairs under fixed detector quotas."""

import argparse
import csv
import heapq
import sys
from pathlib import Path

import numpy as np
from ortools.graph.python import min_cost_flow


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("cifake", "tiny_genimage")
SCALE = 100_000_000
PENALTY = 0.05


def load(dataset):
    with np.load(ROOT / "data" / f"{dataset}.npz", allow_pickle=False) as archive:
        return dict(archive)


def highest(scores, ties, eligible, quota):
    """Sort each detector independently with stable source order as the last tie break."""
    chosen = np.zeros_like(eligible)
    for detector, count in enumerate(quota):
        rows = np.flatnonzero(eligible[:, detector])
        if len(rows) < count:
            raise ValueError("Insufficient candidates for a detector quota")
        order = np.lexsort((ties[rows, detector], -scores[rows, detector]))
        chosen[rows[order[:count]], detector] = True
    return chosen


def referrals(data, percent=20):
    votes = data["verdict"]
    quota = data["stable"].sum(axis=0) * percent // 100
    positive = votes.sum(axis=1, keepdims=True)
    dissent = np.where(votes, votes.shape[1] - positive, positive)
    baseline = highest(dissent, data["tie"], np.ones_like(votes), quota)
    return quota, baseline, baseline & votes


def independent(scores, ties, eligible, mandatory, quota):
    priority = np.broadcast_to(scores[:, None], eligible.shape) if scores.ndim == 1 else scores
    free = quota - mandatory.sum(axis=0)
    return mandatory | highest(priority, ties, eligible & ~mandatory, free)


def greedy(scores, ties, eligible, mandatory, quota, penalty=PENALTY):
    """Keep the best remaining offer for each image on a max-priority queue."""
    chosen = mandatory.copy()
    available = eligible & ~mandatory
    remaining = (quota - mandatory.sum(axis=0)).tolist()
    needed = sum(remaining)
    priority = np.broadcast_to(scores[:, None], chosen.shape) if scores.ndim == 1 else scores
    used = mandatory.sum(axis=1)
    # All remaining offers for a source incur the same repeat penalty.
    # Their order within that source therefore stays fixed.
    order = np.lexsort((ties, -priority, ~available), axis=1)
    lengths = available.sum(axis=1).tolist()
    rows = np.flatnonzero(available.any(axis=1))
    cols = order[rows, 0]
    cost = penalty * used[rows] - priority[rows, cols]
    heap = list(zip(cost.tolist(), ties[rows, cols].tolist(), rows.tolist(), cols.tolist()))
    heapq.heapify(heap)
    cursor = [0] * len(chosen)
    while needed:
        _, _, i, j = heapq.heappop(heap)
        if remaining[j]:
            chosen[i, j] = True
            remaining[j] -= 1
            used[i] += 1
            needed -= 1
        cursor[i] += 1
        while cursor[i] < lengths[i]:
            j = order[i, cursor[i]]
            if remaining[j]:
                key = penalty * int(used[i]) - priority[i, j]
                heapq.heappush(heap, (key, ties[i, j], i, j))
                break
            cursor[i] += 1
    return chosen


def optimal(scores, verdict, mandatory, quota, penalty=PENALTY, reverse=False):
    """Send each detector's remaining supply through unit-capacity image arcs."""
    n, m = verdict.shape
    free = quota - mandatory.sum(axis=0)
    if not free.sum():
        return mandatory.copy(), 0
    eligible = ~verdict & (free > 0)
    rows, cols = np.nonzero(eligible)
    image, repeat = np.nonzero(np.arange(m) < eligible.sum(axis=1, keepdims=True))
    if reverse:
        rows, cols = rows[::-1].copy(), cols[::-1].copy()
        image, repeat = image[::-1].copy(), repeat[::-1].copy()
    rows, cols, image = (idx.astype(np.int32) for idx in (rows, cols, image))
    fixed = mandatory.sum(axis=1)
    costs = (fixed[image] + repeat) * round(SCALE * penalty)
    costs -= np.rint(scores[image] * SCALE).astype(np.int64)
    graph = min_cost_flow.SimpleMinCostFlow()
    sink = m + n
    arcs = graph.add_arcs_with_capacity_and_unit_cost(
        cols, m + rows, np.ones(len(rows), np.int64), np.zeros(len(rows), np.int64)
    )
    graph.add_arcs_with_capacity_and_unit_cost(
        m + image, np.full(len(image), sink, np.int32), np.ones(len(image), np.int64), costs
    )
    for j, amount in enumerate(free):
        graph.set_node_supply(j, int(amount))
    graph.set_node_supply(sink, -int(free.sum()))
    if graph.solve() != graph.OPTIMAL:
        raise RuntimeError("Could not satisfy all detector quotas")
    take = graph.flows(arcs).astype(bool)
    chosen = mandatory.copy()
    chosen[rows[take], cols[take]] = True
    return chosen, int(graph.optimal_cost())


def allocate(data):
    quota, baseline, fixed = referrals(data)
    scores, votes, ties = data["score"], data["verdict"], data["tie"]
    queues = {
        "D": baseline,
        "PA": independent(scores, ties, ~votes, fixed, quota),
        "PD": greedy(scores, ties, ~votes, fixed, quota),
        "Flow": optimal(scores, votes, fixed, quota)[0],
    }
    for queue in queues.values():
        if not np.array_equal(queue & votes, fixed) or not np.array_equal(queue.sum(0), quota):
            raise ValueError("Allocation changed a mandatory decision or detector quota")
    return queues


def metrics(chosen, errors):
    found = chosen & errors
    return int(found.sum()), int(found.any(axis=1).sum()), int(chosen.any(axis=1).sum())


def emit(records):
    rows = iter(records)
    first = next(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(first), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)


def objective(scores, chosen, fixed, penalty=PENALTY):
    prior = fixed.sum(axis=1)
    extra = (chosen & ~fixed).sum(axis=1)
    repeats = prior * extra + extra * (extra - 1) // 2
    return float(np.sum(scores * extra - penalty * repeats))


def report(dataset):
    data = load(dataset)
    queues = allocate(data)
    votes = data["verdict"]
    fixed = queues["D"] & votes
    authentic = ~data["synthetic"]
    flags = authentic & votes.any(axis=1)
    referred = authentic & fixed.any(axis=1)
    majority = authentic & (votes.sum(axis=1) >= 4)
    errors = votes != data["synthetic"][:, None]
    scores = data["score"]
    free_slots = int(queues["D"].sum() - fixed.sum())
    optimum = objective(scores, queues["Flow"], fixed)
    for rule, chosen in queues.items():
        hits, covered, opened = metrics(chosen, errors)
        value = objective(scores, chosen, fixed)
        yield dict(
            dataset=dataset,
            rule=rule,
            slots=chosen.sum(),
            errors=hits,
            images_with_errors=covered,
            images_opened=opened,
            objective=round(value, 6),
            gap_per_1000=round(1000 * (optimum - value) / free_slots, 6),
            mandatory_pairs=fixed.sum(),
            mandatory_false_flags=(fixed & errors).sum(),
            flagged_authentic=flags.sum(),
            referred_authentic=referred.sum(),
            coverage_pct=round(100 * referred.sum() / flags.sum(), 2),
            majority_false_flags=majority.sum(),
            majority_referred=(majority & referred).sum(),
        )


def sensitivity(dataset):
    data = load(dataset)
    votes, scores = data["verdict"], data["score"]
    errors = votes != data["synthetic"][:, None]
    for percent in (5, 10, 15, 20, 30, 40):
        quota, _, fixed = referrals(data, percent)
        for penalty in (0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1):
            chosen = greedy(scores, data["tie"], ~votes, fixed, quota, penalty)
            flow, _ = optimal(scores, votes, fixed, quota, penalty)
            h1, c1, _ = metrics(chosen, errors)
            h2, c2, _ = metrics(flow, errors)
            gain = objective(scores, flow, fixed, penalty) - objective(scores, chosen, fixed, penalty)
            yield dict(
                dataset=dataset,
                quota_pct=percent,
                penalty=penalty,
                objective_gain=round(gain, 6),
                greedy_errors=h1,
                flow_errors=h2,
                greedy_images=c1,
                flow_images=c2,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true", help="Compare six quotas and ten penalties")
    compute = sensitivity if parser.parse_args().sweep else report
    emit(row for name in DATASETS for row in compute(name))
