"""Exact-cost selection used in the Final-D-local benchmark."""

def integers(values, absolute=True):
    pairs = [(abs(float(x)) if absolute else float(x)).as_integer_ratio() for x in values]
    power = max((den.bit_length() - 1 for _, den in pairs), default=0)
    return [num << (power - den.bit_length() + 1) for num, den in pairs], power


def exact_select(ids, costs, utilities, budget):
    """Inherited integer DP with group-ID lexicographic ties (pilot.py)."""
    states = {0: (0, ())}
    for gid, cost, utility in sorted(zip(ids, costs, utilities)):
        for total in sorted(list(states), reverse=True):
            if total + cost > budget:
                continue
            score, chosen = states[total]
            candidate = (score + utility, chosen + (gid,))
            previous = states.get(total + cost)
            if previous is None or candidate[0] > previous[0] or (candidate[0] == previous[0] and candidate[1] < previous[1]):
                states[total + cost] = candidate
    return states.get(budget)
