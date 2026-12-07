"""Frozen experiment settings. Changing these changes the reported result."""

SEED_TRAIN = 7506
SEED_DEV = 7507
SEED_TEST = 7508
SEED_QLEARNING = 7506

N_PER_SCENARIO_TRAIN = 50
N_PER_SCENARIO_DEV = 4
N_PER_SCENARIO_TEST = 40

SCENARIOS = ("clean", "missing", "tool_failure")
ACTIONS = (
    "fetch_record",
    "fetch_history",
    "run_compute",
    "check",
    "retry",
    "stop",
)

MAX_STEPS = 8
STEP_COST = 0.1
SUCCESS_REWARD = 1.0

QL_ALPHA = 0.4
QL_GAMMA = 1.0
QL_EPOCHS = 80
QL_EPS_END = 0.05
QL_INIT = 1.0

ITEMS = ("battery", "sensor", "motor", "cable", "valve", "filter")
HORIZONS = (7, 14, 28)
BUDGETS = (20, 40, 80)

MODEL_ID = "Qwen/Qwen3-0.6B"
PROMPT_ID = "planner-v2"
PARSER_PROMPT_ID = "parser-v2"
MAX_NEW_TOKENS = 32
TORCH_THREADS = 4
