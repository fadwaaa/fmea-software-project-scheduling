from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# Model parameters
THETA_OVERLAP = 1.0        # minimum overlap for parallel scheduling, Eq. (6)
OMEGA = 2.0                # occurrence for developers from different teams
T_REF = 1.0                # base duration per story point (intermediate developer)
ALPHA = 2 / 3              # experience factor, advanced developers
BETA = 4 / 3               # experience factor, beginners
DETECTION = (1, 2, 3)      # both / one / neither skill covered

# Algorithms
ALGORITHMS = ("NSGA2", "NSGA3", "SMSEMOA")
POP_SIZE = 500
N_GEN = 300                # 500 + 299 x 500 = 150,000 evaluations per run
SBX_PROB, SBX_ETA = 0.9, 20
PM_PROB, PM_ETA = 0.9, 20
NSGA3_PARTITIONS = 30      # Das and Dennis, 496 reference directions

# Instances and seeds
MAIN_INSTANCES = ("small_low", "small_high", "medium_low", "medium_high", "large_low", "large_high")
SEEDS = tuple(range(2000, 2030))           # main experiment and ablation
BASELINE_SEEDS = tuple(range(2000, 2010))  # constructive baseline
EXACT_SEEDS = tuple(range(2000, 2010))     # small instance of the exact Pareto front
ADDITIONAL_SEEDS = (2000, 2001, 2002)      # three seeds per additional instance

# Floating-point round-off allowed when comparing times (repaired schedules touch the boundaries exactly)
EPS = 1e-9
