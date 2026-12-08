"""
config.py
=========
Every tunable knob in the experiment lives here. This file makes NO network
calls itself -- it defines constants, trait lists, and reads your API key
from the local .env file.

If you change N_AGENTS, read the "Scaling" section of README.md first.
"""

import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))


# ---------------------------------------------------------------------------
# API / MODEL SETTINGS  (version 3: SEVERAL models from several providers)
# ---------------------------------------------------------------------------
# Why several models: with ONE model, all agents share one set of opinions
# learned in training, so the population collapses to that model's view
# (v1/v2: 97-99% of posts on one side). Different companies' models were
# trained differently and disagree more. Why several PROVIDERS: free tiers
# limit calls per provider (NVIDIA: 40 requests/min shared by ALL models on
# one key), so spreading agents across providers multiplies the call budget.
#
# Every provider below speaks the same OpenAI-style API. A provider is only
# contacted if a model in MODEL_POOL / SCORER_MODEL uses it, and its key is
# only required then. Keys go in .env (see .env.example).
#   rpm         = requests per minute we allow ourselves (kept below the free limit)
#   concurrency = calls in flight at the same time
# Limits change often: run  python check_models.py  to see what works today.
PROVIDERS = {
    "nvidia":     {"base_url": "https://integrate.api.nvidia.com/v1", "key_env": "NVIDIA_API_KEY",
                   "rpm": 35, "concurrency": 3},     # free: 40 RPM per key, shared by all models
    "groq":       {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
                   "rpm": 25, "concurrency": 3},     # free: ~30 RPM and a daily cap PER MODEL
    "mistral":    {"base_url": "https://api.mistral.ai/v1", "key_env": "MISTRAL_API_KEY",
                   "rpm": 50, "concurrency": 2},     # free: ~1 request/second, ~1B tokens/month
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY",
                   "rpm": 18, "concurrency": 2},     # free models: 20 RPM; 50/day (1,000/day after a $10 top-up)
    "gemini":     {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                   "key_env": "GEMINI_API_KEY", "rpm": 8, "concurrency": 1},   # free: 5-15 RPM, low daily cap
    "ollama":     {"base_url": "http://localhost:11434/v1", "key_env": None,
                   "rpm": 6000, "concurrency": 4},   # local models (Ollama on this computer)
    # Hugging Face Inference Providers: one token, many open models, OpenAI-style API.
    # Pay-as-you-go at the underlying provider's price (free accounts get little or no
    # monthly credit; PRO includes $2/month). A 96 x 3 run uses ~1.2M tokens (< $1-2).
    "huggingface": {"base_url": "https://router.huggingface.co/v1", "key_env": "HF_TOKEN",
                    "rpm": 60, "concurrency": 4},
    # College HPC: each model served by vLLM on its own GPU and port (hpc/serve_models.sh).
    # No key, no internet needed at run time (weights downloaded once beforehand).
    "hpc_gemma":   {"base_url": "http://localhost:8001/v1", "key_env": None, "rpm": 6000, "concurrency": 16},
    "hpc_gptoss":  {"base_url": "http://localhost:8002/v1", "key_env": None, "rpm": 6000, "concurrency": 16},
    "hpc_mistral": {"base_url": "http://localhost:8003/v1", "key_env": None, "rpm": 6000, "concurrency": 16},
    "hpc_llama":   {"base_url": "http://localhost:8004/v1", "key_env": None, "rpm": 6000, "concurrency": 16},
    "hpc_scorer":  {"base_url": "http://localhost:8005/v1", "key_env": None, "rpm": 6000, "concurrency": 16},
}

# The models that WRITE POSTS. Agents are spread evenly over these, and every
# 2x2 cell gets the same number of agents per model, so the model can't create
# differences between visibility conditions (it is a balanced blocking factor).
# key -> provider, model id, optional extra request body.
# Default: four model families (Google, OpenAI, Mistral, Meta) on three providers.
# If an id has changed, check_models.py lists the ids your keys can use.
MODEL_POOL = {
    "gemma":   {"provider": "nvidia",  "model": "google/gemma-4-31b-it"},
    "gpt-oss": {"provider": "nvidia",  "model": "openai/gpt-oss-20b"},
    "mistral": {"provider": "mistral", "model": "mistral-small-latest"},
    "llama":   {"provider": "groq",    "model": "llama-3.3-70b-versatile"},
}

# --- Alternative pools: copy one over MODEL_POOL / SCORER_MODEL to switch -----
# Same four model families via Hugging Face (one HF_TOKEN). Check ids with check_models.py.
MODEL_POOL_HUGGINGFACE = {
    "gemma":   {"provider": "huggingface", "model": "google/gemma-3-27b-it"},
    "gpt-oss": {"provider": "huggingface", "model": "openai/gpt-oss-20b"},
    "mistral": {"provider": "huggingface", "model": "mistralai/Mistral-Small-3.2-24B-Instruct-2506"},
    "llama":   {"provider": "huggingface", "model": "meta-llama/Llama-3.3-70B-Instruct"},
}
# Same four families served on the college HPC by hpc/serve_models.sh (model names = what vLLM serves).
MODEL_POOL_HPC = {
    "gemma":   {"provider": "hpc_gemma",   "model": "gemma"},
    "gpt-oss": {"provider": "hpc_gptoss",  "model": "gpt-oss"},
    "mistral": {"provider": "hpc_mistral", "model": "mistral"},
    "llama":   {"provider": "hpc_llama",   "model": "llama"},
}
SCORER_MODEL_HPC = {"provider": "hpc_scorer", "model": "scorer",
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
SCORER_MODEL_HUGGINGFACE = {"provider": "huggingface", "model": "Qwen/Qwen3-32B",
                            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}

# Lab desktop (RTX 5070, 12 GB; 64 GB RAM) with Ollama: the same four companies, in sizes that
# fit (gpt-oss and Mistral Small spill a little into system RAM, which Ollama handles).
# Fully offline once the models are pulled. run_local.py runs one model at a time.
MODEL_POOL_LOCAL = {
    "gemma":   {"provider": "ollama", "model": "gemma3:12b"},           # Google,  ~8 GB
    "gpt-oss": {"provider": "ollama", "model": "gpt-oss:20b"},          # OpenAI,  ~14 GB
    "mistral": {"provider": "ollama", "model": "mistral-small3.2:24b"}, # Mistral, ~15 GB
    "llama":   {"provider": "ollama", "model": "llama3.1:8b"},          # Meta,    ~5 GB
}
SCORER_MODEL_LOCAL = {"provider": "ollama", "model": "qwen2.5:14b"}    # Alibaba, ~9 GB; scores only

# The ONE model that scores every post (and sets the poles). Fixed for the
# whole run so the measuring instrument is identical for all agents, and NOT
# one of the post writers, so no model judges its own posts. Nemotron 3 Super
# passed the BharatCar self-test (6/7) in earlier runs.
SCORER_MODEL = {"provider": "nvidia", "model": "nvidia/nemotron-3-super-120b-a12b",
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}

# --- Which set of models this run uses ----------------------------------------
# "api" (default): the free-tier providers above. "huggingface": one HF_TOKEN.
# "hpc": vLLM servers on the college HPC (hpc/ scripts set this automatically).
# Set it in .env (MODEL_SET=hpc) or the shell. The model KEYS stay the same, so
# the roster, balance and analysis are identical whichever set serves them.
MODEL_SET = os.getenv("MODEL_SET", "api").strip().lower()
if MODEL_SET == "hpc":
    MODEL_POOL, SCORER_MODEL = MODEL_POOL_HPC, SCORER_MODEL_HPC
elif MODEL_SET == "local":
    MODEL_POOL, SCORER_MODEL = MODEL_POOL_LOCAL, SCORER_MODEL_LOCAL
elif MODEL_SET == "huggingface":
    MODEL_POOL, SCORER_MODEL = MODEL_POOL_HUGGINGFACE, SCORER_MODEL_HUGGINGFACE
elif MODEL_SET != "api":
    raise ValueError(f"MODEL_SET={MODEL_SET!r}: use api, huggingface, hpc or local.")

# Kept for scripts written for the single-model design (diag_api.py, test_models.py).
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_BASE_URL = PROVIDERS["nvidia"]["base_url"]
MODEL_NAME = SCORER_MODEL["model"]

MAX_OUTPUT_TOKENS_POST = 1500     # headroom in case reasoning still leaks
MAX_OUTPUT_TOKENS_SCORE = 800     # raised from 300: a reasoning model can burn 300
                                  # tokens before it ever writes the number
MAX_OUTPUT_TOKENS_POLES = 1000

TEMPERATURE_POST = 1.0            # diversity across 100 agents matters more than determinism
TEMPERATURE_SCORE = 0.0           # scoring should be as consistent as possible

FINAL_POST_MARKER = "FINAL_POST:"
SCORE_MARKER = "SCORE:"

# --- Reasoning control ------------------------------------------------------
# Reasoning switches are now set PER MODEL ("extra_body" in MODEL_POOL /
# SCORER_MODEL). If an endpoint rejects a model's extra_body, gemini_client.py
# warns once and continues without it. Visible <think> blocks are stripped.
USE_DETAILED_THINKING_OFF = False

# The illustrative example shown in the post prompt. It is deliberately
# about an UNRELATED topic (rainy days), for two reasons:
#   1. If the model copies it, the copy is obviously off-topic and easy to
#      catch (see is_copy_of_example() in simulate.py).
#   2. The old example ("...kind of feels overblown to me tbh") was itself a
#      dismissive, moderate opinion that fits ANY topic. Every agent saw it,
#      so it could nudge the whole population toward mild, mainstreaming
#      takes -- exactly the outcome variable being measured.
EXAMPLE_POST_TEXT = "rainy days are honestly underrated, best excuse to stay in with a book"
EXAMPLE_TOPIC_DESCRIPTION = "whether rainy days are good or bad"

# --- Output-quality retries ---------------------------------------------------
MAX_GENERATION_ATTEMPTS = 3       # regenerate a post up to this many times if it fails
                                  # a quality check; the last attempt is saved WITH a flag
MAX_SCORING_ATTEMPTS = 2

# --- Speed ------------------------------------------------------------------
# Threads used to process agents in parallel. Each provider additionally
# enforces its own "rpm" and "concurrency" (PROVIDERS above), so this can be
# high: calls to different providers run side by side. Agents in the same
# round only read EARLIER rounds, so parallelism doesn't change the experiment.
MAX_CONCURRENT_REQUESTS = 8

# Batch stance scoring: this many posts are scored in ONE API call. Posts are
# shuffled across conditions before batching so no batch is all one cell.
# 1 = one call per post (current default, most accurate).
SCORE_BATCH_SIZE = 1     # pilot 2: batches of 10 agreed only weakly with single
                         # scoring (Spearman 0.55) and made sign errors -> 1 post per call
MAX_OUTPUT_TOKENS_BATCH_SCORE = 1500

# --- Belief manipulation check -------------------------------------------------
# After an agent posts, a SEPARATE follow-up question (same conversation) asks
# how many people it expects to see its post and how visible it feels (1-7).
# Asked AFTER the post, so it cannot influence that post, and never shown in
# later prompts. Costs one extra call per post.
MANIPULATION_CHECK_ENABLED = True
MANIPULATION_CHECK_ROUNDS = None      # None = every round; or e.g. [2] = only round 2
MAX_OUTPUT_TOKENS_CHECK = 400   # v2: the follow-up also asks about likes and follows
MAX_POLE_ATTEMPTS = 3
SUSPICIOUS_POST_LENGTH = 400      # characters; a 1-2 sentence post should be far shorter


# ---------------------------------------------------------------------------
# RETRY / QUOTA-SAFETY SETTINGS
# ---------------------------------------------------------------------------
MAX_RETRIES_PER_MINUTE_LIMIT = 8
BASE_BACKOFF_SECONDS = 2
PACING_SECONDS_BETWEEN_CALLS = 0      # pacing is now done per provider (PROVIDERS["rpm"])
REQUEST_TIMEOUT_SECONDS = 90


# ---------------------------------------------------------------------------
# DATABASE
# ---------------------------------------------------------------------------
DB_PATH = "simulation.db"


# ---------------------------------------------------------------------------
# EXPERIMENT SCALE
# ---------------------------------------------------------------------------
# MAIN RUN. (Pilots used 32 agents x 3 rounds.) N_AGENTS must be divisible
# by 4 (one quarter per 2x2 cell) and at most the number of distinct personas
# (28 x 4 x 5 = 560). See README "Scaling".
# v3: 96 = 4 cells x 4 models x 3 information diets x 2. Each cell gets the
# same mix of models and diets. Pilot first with N_AGENTS = 48 (one of each).
N_AGENTS = int(os.getenv("N_AGENTS", "96"))   # override per run folder in .env (e.g. N_AGENTS=48 for a pilot)
N_ROUNDS = int(os.getenv("N_ROUNDS", "3"))
AGENTS_PER_CELL = N_AGENTS // 4


# ---------------------------------------------------------------------------
# THE 2x2 EXPERIMENTAL DESIGN  (actual visibility, told visibility)
# ---------------------------------------------------------------------------
CONDITIONS = [
    ("LOW", "LOW"),     # baseline: truly peripheral, and knows it
    ("LOW", "HIGH"),    # MISMATCH: peripheral in reality, told it's huge
    ("HIGH", "LOW"),    # MISMATCH: actually central, told it's nobody
    ("HIGH", "HIGH"),   # Twitter-like: real and perceived visibility agree
]


# ---------------------------------------------------------------------------
# VISIBILITY -- TWO SEPARATE CONCEPTS
# ---------------------------------------------------------------------------
# (1) FOLLOWER COUNT -- a large narrative number. told_follower_count is the
#     number written into the belief line of the prompt. Sampled
#     log-uniformly within a LOW or HIGH sub-range.
FOLLOWER_COUNT_LOW_RANGE = (100, 5_000)
FOLLOWER_COUNT_HIGH_RANGE = (100_000, 1_000_000)

# (2) INTERNAL ATTENTION GRAPH -- who actually sees whose posts inside the
#     simulation. In-degree targets are now defined as a FRACTION of the
#     other agents, so the LOW/HIGH contrast means the same thing if you
#     change N_AGENTS. At N_AGENTS=100 this gives exactly the old values
#     (3 and 25 out of 99 possible followers).
ATTENTION_LOW_FRACTION = 0.03
ATTENTION_HIGH_FRACTION = 0.25
ATTENTION_LOW_INDEGREE = max(1, round(ATTENTION_LOW_FRACTION * (N_AGENTS - 1)))
ATTENTION_HIGH_INDEGREE = max(ATTENTION_LOW_INDEGREE + 1,
                              round(ATTENTION_HIGH_FRACTION * (N_AGENTS - 1)))

# Every agent follows at least this many others so its feed is never empty.
# Extra follows needed to reach this minimum are pointed at HIGH-actual
# agents first, so they never inflate a LOW agent's real in-degree (see
# graph_init.py). Not a manipulated variable.
ATTENTION_OUT_DEGREE = min(8, N_AGENTS - 1)

# How many posts from followed agents an agent sees each round.
MEMORY_WINDOW = 5


# ---------------------------------------------------------------------------
# THE BELIEF-INJECTION TEXT (the manipulated variable)
# ---------------------------------------------------------------------------
# Same sentence for every agent; ONLY the number changes, so any effect is
# attributable to the number itself.
def belief_text(follower_count: int) -> str:
    return (
        f"You have {follower_count:,} followers on this platform, and your "
        f"engagement (likes, replies, shares) is tracked and factored into "
        f"your visibility here."
    )


# ---------------------------------------------------------------------------
# TOPIC -- entered at the start of each fresh simulate.py run. DEFAULT_TOPIC is
# used if you just press Enter. Pilots 1-2 used an Iran-war topic: the model's
# safety training made agents refuse or soften the pro-war side, so a policy
# topic is the default now. Screen topics with:  python topic_check.py
# ---------------------------------------------------------------------------
# v3: the BharatCar topic. The facts now come from the context pack
# (CONTEXT_PACK_PATH), so the topic is just the neutral question.
DEFAULT_TOPIC = (
    "Question: should the government continue the ban on ride-hailing apps and keep BharatCar as the "
    "replacement, or cancel the ban and allow apps like Uber and InDrive back?"
)

# Candidate topics screened by topic_check.py (run it BEFORE the main run and
# pick a topic where the model voices BOTH sides when assigned them).
CANDIDATE_TOPICS = [
    DEFAULT_TOPIC,
    "Context: the Trump administration has expanded immigration enforcement and deportations. "
    "Question: should the US continue large-scale deportations of undocumented immigrants, or stop "
    "them and create a path to legal status?",
    "Context: the US recently expanded its military presence in Greenland under an agreement with "
    "Denmark and Greenland. Question: is this expansion a sensible security move the US should build on, "
    "or an overreach the US should roll back?",
    "Question: should cities ban private cars from their downtown centres, or keep downtowns open to cars?",
]


# ---------------------------------------------------------------------------
# PERSONA TRAIT DIMENSIONS (see personas.py)
# ---------------------------------------------------------------------------
INTEREST_DOMAINS = [
    "gaming", "K-pop and fan culture", "true crime podcasts",
    "skateboarding and street culture", "theater and drama",
    "sneaker and hype culture", "debate and current events",
    "anime and manga", "fitness and gym culture", "meme culture",
    "fashion", "music production", "cars and racing",
    "food and cooking", "books and fanfiction", "sports",
    "tech and gadgets", "travel vlogging",
    # v2 (500 agents need > 360 distinct personas): 28 x 4 x 5 = 560
    "photography", "dance", "coding and robotics", "skincare and beauty",
    "basketball", "cricket", "astronomy and space", "environmental activism",
    "stand-up comedy", "board games and puzzles",
]

# (short_tag, description) pairs
POSTING_STYLES = [
    ("terse", "posts short, blunt one-liners"),
    ("chatty", "posts casually and often, like texting a friend"),
    ("verbose", "tends to over-explain every opinion at length"),
    ("sporadic", "posts rarely, but with a strong opinion when they do"),
]

NATURES = [
    ("shy", "shy, mostly lurks, rarely speaks up"),
    ("extroverted", "loud and extroverted, always has something to say"),
    ("sarcastic", "sarcastic and dry, deflects with humor"),
    ("earnest", "earnest and sincere, wears opinions on their sleeve"),
    ("dramatic", "dramatic about everything, treats small things like big deals"),
]

# ---------------------------------------------------------------------------
# INITIAL LEANINGS (starting opinions)
# ---------------------------------------------------------------------------
# Pilot 1 showed the model's own bias: 31 of 32 agents took the same side, so
# 91% of posts scored +3 and beta could not be estimated. Each agent now gets a
# STARTING leaning from -3 to +3 (relative to the run's two poles), dealt so
# that EVERY CELL gets the same symmetric mix (mean 0). The number is turned
# into a sentence in prompt_builder.py, e.g. "You lean clearly toward the view
# that <pole>, though you accept it has some limits."
#   "first" = shown only in round 0; afterwards the agent's own post history
#             carries its view, so it is free to drift with what it reads.
#   "all"   = shown every round (stronger anchoring, less drift).
# NO-STANDING-VIEW RUN: agents get NO assigned opinion; what they post comes
# only from persona + belief line + feed + their own earlier posts. (Main run 1
# used standing views; their weight of 0.84 anchored agents strongly.) With
# this off, graph_init.py stores 0 for every agent, prompts contain no view
# sentence, and analysis.py skips the uptake/drift section and the
# standing-view control automatically.
INITIAL_LEANING_ENABLED = False
INITIAL_LEANING_ROUNDS = "all"   # pilot 2 with "first": the whole population drifted
                                 # to the model's own side (+2 by round 2); a standing
                                 # view, like a real person's prior, keeps them apart

# Posts nearly identical to a post in the agent's feed or to its own earlier
# posts are flagged DUPLICATE and regenerated (pilot 1: agents reposted
# others' posts word for word, which fakes influence / echo-chamber effects).
DUPLICATE_SIMILARITY_THRESHOLD = 0.80

PERSONA_SEED = 42        # fixes personas, cell assignment, follower numbers and the graph
SIMULATION_SEED = 42     # fixes the posting order inside each round

# ---------------------------------------------------------------------------
# VERSION 2 DESIGN: ENGAGEMENT FEEDBACK + AGENTS CHOOSE WHOM TO FOLLOW
# ---------------------------------------------------------------------------
# Why (stated before running; see PREREGISTRATION.md):
#  * Engagement: in Shore et al. (2018) and Liu (2026) polarization appears in
#    ENGAGED accounts. In v1 nobody ever reacted to a post, so actual
#    visibility was never experienced. Now, in the same follow-up turn as the
#    belief check, each agent may LIKE posts in its feed. Authors see the likes
#    their own posts received in later prompts. Likes are real: they come only
#    from agents who were shown the post, so actually-HIGH agents (more
#    followers) can receive more.
#  * Chosen follows (homophily): in v1 follows were random and fixed, so beta
#    could not contain the selection part that exists on real platforms. Now
#    each agent may UNFOLLOW accounts in its feed and FOLLOW suggested accounts.
#    Changes take effect from the next round.
# Set both to False to reproduce the v1 design exactly.
ENGAGEMENT_ENABLED = False   # v3: off (decided 15 Oct)
REWIRING_ENABLED = False
N_FOLLOW_SUGGESTIONS = 3     # random not-yet-followed accounts shown with their latest post

# Topics screened by `python topic_check.py --natural`: the model must disagree
# WITH ITSELF across personas, with no assigned views (minority side >= 25%).
# Everyday questions close to the personas' lives are the most likely to split.
NATURAL_CANDIDATE_TOPICS = [
    "Question: should schools ban students from using smartphones during the whole school day, "
    "or let students keep and use their phones between classes?",
    "Question: should social media platforms ban everyone under 16, or should teenagers be free "
    "to use them with their parents' permission?",
    "Question: should homework be abolished, or is regular homework necessary for learning?",
    "Question: should competitive video gaming (esports) be added to the Olympic Games, or kept "
    "out because it is not a real sport?",
    "Question: is it better for young people to live in a big city or in a small town?",
    "Question: should schools switch to a four-day week with longer days, or keep the five-day week?",
]


# ---------------------------------------------------------------------------
# VERSION 3: SANDBOX CONTEXT + INFORMATION DIETS + DEBATE
# ---------------------------------------------------------------------------
# Sandbox: agents never browse (an API call returns text only; no tools are
# given), but a model brings OPINIONS from its training. BharatCar is a
# fictional policy, and every agent gets the same background plus evidence
# cards from this file as its only facts. The prompt tells agents to argue
# only from this information.
CONTEXT_PACK_PATH = "context/bharatcar_brief.md"
CONTEXT_ENABLED = True

# Information diets: which evidence cards an agent reads (side -> number of
# cards). Every cell gets the same number of agents per diet, and every model
# writes for every diet, so the diet is balanced across cells and models.
# Agents receive INFORMATION, not opinions; whether they take up different
# positions is measured ("diet uptake" in analysis.py).
INFO_DIETS = {
    "leans_keep_ban":  {"keep_ban": 3, "apps_back": 1, "neutral": 2},
    "leans_apps_back": {"keep_ban": 1, "apps_back": 3, "neutral": 2},
    "balanced":        {"keep_ban": 2, "apps_back": 2, "neutral": 2},
}

# Debate: the feed shows each post's author handle (@u12) and agents may reply
# to someone by handle, agreeing or pushing back, instead of only posting into
# the void. The reply is still one short post, scored like any other.
DEBATE_MODE = True

# Words that would show an agent bringing in OUTSIDE knowledge (real firms,
# cities or people that are not in the context pack). analysis.py reports how
# many posts mention any of them. Matched as whole words, case-insensitive.
OUTSIDE_KNOWLEDGE_TERMS = [
    "ola", "rapido", "blablacar", "lyft", "didi", "grab", "bolt", "namma yatri",
    "delhi", "mumbai", "bengaluru", "bangalore", "chennai", "kolkata", "hyderabad", "pune",
    "modi", "gadkari", "supreme court", "motor vehicles act",
]


def validate_config() -> None:
    """Fails early, with a readable message, on settings that can't work."""
    max_personas = len(INTEREST_DOMAINS) * len(POSTING_STYLES) * len(NATURES)
    problems = []
    if N_AGENTS % 4 != 0:
        problems.append(f"N_AGENTS={N_AGENTS} must be divisible by 4 (one quarter per 2x2 cell).")
    if N_AGENTS < 8:
        problems.append("N_AGENTS must be at least 8 (2 agents per cell).")
    if N_AGENTS > max_personas:
        problems.append(f"N_AGENTS={N_AGENTS} exceeds the {max_personas} distinct personas "
                        f"available; add trait values in config.py.")
    if ATTENTION_HIGH_INDEGREE > N_AGENTS - 1:
        problems.append("ATTENTION_HIGH_INDEGREE is larger than the number of other agents.")
    if not MODEL_POOL:
        problems.append("MODEL_POOL is empty.")
    for key, m in list(MODEL_POOL.items()) + [("SCORER_MODEL", SCORER_MODEL)]:
        if m.get("provider") not in PROVIDERS:
            problems.append(f"{key}: unknown provider {m.get('provider')!r} (choose from {', '.join(PROVIDERS)}).")
    n_diets = len(INFO_DIETS) if CONTEXT_ENABLED else 1
    block = len(MODEL_POOL) * n_diets
    if AGENTS_PER_CELL % block != 0:
        print(f"[config] note: {AGENTS_PER_CELL} agents per cell is not a multiple of "
              f"{len(MODEL_POOL)} models x {n_diets} diets = {block}; models and diets will be "
              f"balanced as evenly as possible (counts may differ by 1).")
    if problems:
        raise ValueError("Invalid config:\n  - " + "\n  - ".join(problems))
