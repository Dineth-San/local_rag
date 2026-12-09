"""Single source of truth for models, hosts, and tunable knobs."""

# Services
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "documents"

# Models
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768  # nomic-embed-text output size
LLM_MODEL = "llama3.2"
SPARSE_MODEL = "Qdrant/bm25"

# Named vectors in the Qdrant collection
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

# Semantic chunking
BREAKPOINT_TYPE = "percentile"  # or "standard_deviation", "interquartile", "gradient"
BREAKPOINT_AMOUNT = 90          # percentile cutoff; lower = more splits
MIN_CHUNK_CHARS = 150
MAX_CHUNK_CHARS = 1500
CHUNK_OVERLAP = 100             # only used when force-splitting oversized chunks

# Summary generation
SUMMARY_SAMPLE_CHARS = 6000     # how much document text the LLM sees
LLM_NUM_CTX = 8192

# Retrieval / re-ranking
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RETRIEVE_K = 40          # candidates pulled from Qdrant
RERANK_TOP_N = 5         # chunks sent to the LLM
RERANK_MIN_SCORE = 0.0  # tune in step 5 (see below)

MAX_TOOL_CALLS = 3
HISTORY_TURNS = 6
AGENT_TEMPERATURE = 0
MEMORY_DB_PATH = "chat_memory.sqlite"

# Vision (Phase 5)
USE_LAYOUT_PIPELINE = True
CV_LAB_DIR = "/Users/dineth./Desktop/cv-lab/src"   # run `pwd` in cv-lab to check
CV_PYTHON = ""                  # empty = auto-find cv-lab's .venv
LAYOUT_MODEL_OVERRIDE = ""      # empty = use LAYOUT_MODEL from cv_config.

LAYOUT_PARSE_VLM = False
VLM_MODEL = "qwen2.5vl:3b"
VLM_NUM_CTX = 4096
VLM_MAX_TOKENS = 250
VLM_IMAGE_MAX_SIDE = 768
VLM_TIMEOUT_S = 90
VLM_KEEP_ALIVE = "30s"
FIGURE_CACHE_DB = "figure_cache.sqlite"