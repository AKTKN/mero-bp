"""Scalar arithmetic and exclusion-loop oracle for the versioned IBM-style format."""

from fractions import Fraction
import math

MASK = 2**64 - 1


def mix(number):
    number = (number ^ (number >> 30)) * 0xBF58476D1CE4E5B9 & MASK
    number = (number ^ (number >> 27)) * 0x94D049BB133111EB & MASK
    return number ^ (number >> 31)


def uniform(seed, shot, leg, variable):
    key = mix(seed) ^ mix(shot + 0x9E3779B97F4A7C15 & MASK)
    key ^= mix(leg + 0xD1B54A32D192ED03 & MASK)
    key ^= mix(variable + 0x8CB92BA72F3D8DD7 & MASK)
    return Fraction(mix(key) >> 32, 2**32)


def nearest(value):
    magnitude = abs(value)
    return (1 if value >= 0 else -1) * int(magnitude + Fraction(1, 2))


def product(value, beta, scale, exact):
    if exact:
        return nearest(Fraction(value * beta, scale))
    digits = reversed(bin(abs(value))[2:])
    magnitude = sum(beta * 2**bit // scale for bit, digit in enumerate(digits) if digit == "1")
    return magnitude if value >= 0 else -magnitude


def decode(rows, probabilities, syndrome, shot, options, cap):
    qmax = 2**options["magnitude_bits"] - 1

    def clip(value):
        return max(-qmax, min(value, qmax))

    def prior(p):
        if p == 0:
            return qmax
        scaled = options["llr_scale"] * (math.log1p(-p) - math.log(p))
        return max(0, clip(nearest(scaled)))

    original = list(map(prior, probabilities))
    marginals = original[:]
    edges = [(row, column) for row, columns in enumerate(rows) for column in columns]
    trajectory = []
    for leg in range(options["maximum_subsequent_legs"] + 1):
        scale = 8 if leg == 0 else options["memory_scale"]
        coeffs = []
        for variable in range(len(original)):
            u = uniform(options["seed"], shot, leg, variable)
            if leg == 0:
                coeffs.append(7)
            elif options["memory_sampling"] == "rounded_continuous":
                coeffs.append(nearest(scale * (Fraction(124, 100) - Fraction(90, 100) * u)))
            else:
                alphabet = options["beta_alphabet"]
                coeffs.append(alphabet[int(len(alphabet) * u)])
        v2c = [original[column] for _, column in edges]
        leg_steps = options["initial_leg_iterations" if leg == 0 else "subsequent_leg_iterations"]
        for step in range(1, leg_steps + 1):
            incoming = []
            for edge, (row, _) in enumerate(edges):
                others = [v2c[i] for i, (r, _) in enumerate(edges) if r == row and i != edge]
                exclusive_min = min(map(abs, others), default=qmax)
                if others:
                    exclusive_min -= exclusive_min // 2**step
                sign = (-1)**(sum(value < 0 for value in others) + syndrome[row])
                incoming.append(sign * exclusive_min)
            effective = []
            for old, orig, beta in zip(marginals, original, coeffs):
                exact = options["memory_product"] == "exact"
                effective.append(clip(product(orig, beta, scale, exact) + old
                                      - product(old, beta, scale, exact)))
            full = [effective[var] + sum(value for (_, col), value in zip(edges, incoming)
                                         if col == var) for var in range(len(original))]
            correction = [int(value <= 0) for value in full]
            v2c = [clip(full[col] - value) for (_, col), value in zip(edges, incoming)]
            marginals = list(map(clip, full))
            unsatisfied = [i for i, row in enumerate(rows)
                           if sum(correction[x] for x in row) % 2 != syndrome[i]]
            trajectory.append(dict(c2v=incoming, v2c=v2c, marginal=marginals,
                                   full_marginal=full, effective_prior=effective, beta=coeffs,
                                   correction=correction, unsatisfied_check_support=unsatisfied,
                                   local_iteration=step, relay_leg=leg + 1))
            if len(trajectory) == cap:
                return trajectory
    return trajectory
