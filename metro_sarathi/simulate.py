"""Discrete-time pedestrian simulation with shared random scenarios."""
import argparse
import json
import math
import random
import statistics

from .core import gini, guidance


def scenario(seed, passengers):
    rng = random.Random(seed)
    loads = [rng.randint(55, 110) for _ in range(6)]
    rates = [rng.uniform(0.1, 0.45) for _ in range(6)]
    coaches = [{"capacity": 120, "load": n, "alight_rate": r} for n, r in zip(loads, rates)]
    # Each passenger has the same arrival, starting point and compliance draw in every strategy.
    people = [(rng.randrange(0, 60), rng.randrange(6)*10 + rng.uniform(-2, 2),
               rng.random(), rng.random()) for _ in range(passengers)]
    return coaches, people


def simulate(seed, strategy, passengers=240, beta=1, eta=0.3, follow=0.6):
    coaches, people = scenario(seed, passengers)
    loads = [round(c["load"]*(1-c["alight_rate"])) for c in coaches]
    agents = [{"arrival": a, "position": x, "start": x, "follow": f < follow,
               "choice": u, "target": None, "boarded": None, "distance": 0.0}
              for a, x, f, u in people]
    distances = [[abs(i-j) for j in range(6)] for i in range(6)]
    previous = None
    oscillations, updates = 0.0, 0
    probs = [[float(i == j) for j in range(6)] for i in range(6)]
    for t in range(360):
        active = [a for a in agents if a["arrival"] <= t and a["boarded"] is None]
        if t % 5 == 0:
            waiting = [0]*6
            for a in active:
                z = min(range(6), key=lambda j: abs(a["position"]-j*10))
                waiting[z] += 1
            if strategy == "none":
                new = [[float(i == j) for j in range(6)] for i in range(6)]
            elif strategy == "emptiest":
                available = [i for i in range(6) if loads[i] < 120]
                best = min(available, key=lambda i: loads[i]/120) if available else None
                new = [[float(j == best) for j in range(6)] for _ in range(6)]
            else:
                current = [{"capacity": 120, "load": loads[i], "alight_rate": 0} for i in range(6)]
                new = guidance(current, waiting, distances, previous, beta, 0.5, eta)["probabilities"]
                previous = new
            if updates:
                oscillations += sum(abs(new[i][j]-probs[i][j]) for i in range(6) for j in range(6))/12
            updates += 1
            probs = new
            for a in active:
                if a["target"] is not None and loads[a["target"]] < 120 and abs(a["position"]-a["target"]*10) <= 0.01 and t >= 60:
                    continue
                zone = min(range(6), key=lambda j: abs(a["position"]-j*10))
                row = probs[zone] if a["follow"] and strategy != "none" else [float(j == zone) for j in range(6)]
                if sum(row) <= 0:
                    a["target"] = None
                    continue
                cumulative, chosen = 0.0, 5
                for j, probability in enumerate(row):
                    cumulative += probability
                    if a["choice"] <= cumulative:
                        chosen = j
                        break
                a["target"] = chosen
        queues = [[] for _ in range(6)]
        for a in active:
            if a["target"] is None:
                continue
            target = a["target"]*10
            distance = target-a["position"]
            step = min(1.2, abs(distance))
            a["position"] += math.copysign(step, distance)
            a["distance"] += step
            if t >= 60 and abs(target-a["position"]) < 0.01:
                queues[a["target"]].append(a)
        if t >= 60:
            for i, queue in enumerate(queues):
                if queue and loads[i] < 120:
                    a = min(queue, key=lambda q: q["arrival"])
                    a["boarded"] = t
                    loads[i] += 1
        if all(a["boarded"] is not None for a in agents):
            break
    boarded = [a for a in agents if a["boarded"] is not None]
    return {"gini": gini(loads), "load_std": statistics.pstdev(loads),
            "boarded_fraction": len(boarded)/passengers,
            "mean_boarding_s": statistics.mean(a["boarded"]-a["arrival"] for a in boarded) if boarded else 0,
            "mean_walk_m": statistics.mean(a["distance"] for a in agents),
            "advice_change": oscillations/max(1, updates-1)}


def summarize(rows):
    out = {}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        sd = statistics.stdev(vals) if len(vals) > 1 else 0
        out[key] = {"mean": statistics.mean(vals), "sd": sd,
                    "ci95_half_width": 1.96*sd/math.sqrt(len(vals))}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--passengers", type=int, default=240)
    p.add_argument("--beta", type=float, default=1)
    p.add_argument("--eta", type=float, default=0.3)
    p.add_argument("--follow", type=float, default=0.6)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--out", default="runs/simulation.json")
    a = p.parse_args()
    if a.runs < 1 or a.passengers < 1 or not 0 <= a.follow <= 1 or not 0 < a.eta <= 1 or a.beta <= 0:
        p.error("Invalid simulation parameters")
    settings = [(b, e, f) for b in (0.5, 1, 2, 4) for e in (0.2, 0.5) for f in (0.3, 0.6, 0.9)] if a.sweep else [(a.beta, a.eta, a.follow)]
    results = []
    for beta, eta, follow in settings:
        for strategy in ("none", "emptiest", "herding_aware"):
            rows = [simulate(42+i, strategy, a.passengers, beta, eta, follow) for i in range(a.runs)]
            results.append({"strategy": strategy, "beta": beta, "eta": eta, "follow": follow,
                            "runs": a.runs, "metrics": summarize(rows)})
    from pathlib import Path
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results if not a.sweep else {"settings": len(settings), "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
