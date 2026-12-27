"""The specs behind each experiment, slowest first. A suite is a list of stages."""

INSTANCES = range(10)
GRID = {2: [2000, 1000, 500, 200], 3: [1000, 500, 200], 5: [1000, 500, 200], 10: [1000, 500, 200]}
SMALL = [1000, 500, 200]
SIZES = [25600, 12800, 6400, 1600, 400]
ORACLES = [(64, 1, 32), (128, 1, 32), (256, 1, 32), (64, 0.5, 32), (64, 1, 64), (256, 0.5, 64)]

grid = [f"grid:{b}:{n}:{i}:{a}" for b, sizes in GRID.items() for n in sizes for i in INSTANCES
        for a in ("best", "rank1", "resolvent", "anneal", "spectral")]

scaling = [f"scale:{n}:{i}" for n in SIZES for i in range(5)]

baselines = ([f"base:s20:20:{n}:{i}" for n in SIZES for i in range(5)]
             + [f"base:grid:2:{n}:{i}" for n in GRID[2] for i in INSTANCES])

first_order = [f"first:10:1000:{i}:1210" for i in range(5, 15)]

departures = []
for b in (2, 3):
    for n in SMALL:
        for i in INSTANCES:
            departures += [f"fact:{b}:{n}:{i}:{d3}:{d4}:{d5}" for d3 in (0, 1) for d4 in (0, 1)
                           for d5 in ((1,) if d3 == 0 else (0, 1))]      # the filter forces D5 on
            departures += [f"rho:{b}:{n}:{i}:{r}" for r in (0.6, 0.7, 0.8, 0.9)]
            departures += [f"clock:{b}:{n}:{i}:{a}:{side}" for a in ("best", "resolvent")
                           for side in ("left", "right")]
departures += [f"sampler:2:{n}:{i}:{k}" for n in SMALL for i in INSTANCES
               for k in ("dense", "lanczos16", "lanczos64", "lanczos128")]

oracle = [f"oracle:{b}:{p}:{d:g}:{q}" for b in (10, 3, 2) for p, d, q in ORACLES]
oracle_walks = [f"owalk:{b}:{n}:{i}:{p}:{d:g}:{q}" for b in (10, 3, 2) for n in (1000, 500)
                for i in range(5) for p, d, q in ORACLES]

SUITES = {"grid": [grid], "scaling": [scaling], "baselines": [baselines],
          "first-order": [first_order], "departures": [departures],
          "oracle": [oracle, oracle_walks]}
