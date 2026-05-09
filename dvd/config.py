import os


def _load_dotenv_if_present() -> None:
	"""Load .env values into os.environ when running local scripts.

	This keeps current behavior for already-exported env vars and only fills
	missing keys from .env.
	"""
	repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
	candidates = [
		os.path.join(os.getcwd(), ".env"),
		os.path.join(repo_root, ".env"),
	]
	for env_path in candidates:
		if not os.path.exists(env_path):
			continue
		with open(env_path, "r", encoding="utf-8") as handle:
			for raw_line in handle:
				line = raw_line.strip()
				if not line or line.startswith("#") or "=" not in line:
					continue
				key, value = line.split("=", 1)
				key = key.strip()
				value = value.strip().strip('"').strip("'")
				if key and key not in os.environ:
					os.environ[key] = value


_load_dotenv_if_present()

# ------------------ video download and segmentation configuration ------------------ #
VIDEO_DATABASE_FOLDER = "./video_database/"
VIDEO_RESOLUTION = "360" # denotes the height of the video 
VIDEO_FPS = 2 # frames per second
CLIP_SECS = 10 # seconds

# ------------------ model configuration ------------------ #
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
GITHUB_MODELS_TOKEN = os.environ.get("GITHUB_MODELS_TOKEN", None)
_OPENAI_API_KEY_RAW = os.environ.get("OPENAI_API_KEY", None)
if "models.inference.ai.azure.com" in OPENAI_BASE_URL:
	OPENAI_API_KEY = GITHUB_MODELS_TOKEN or _OPENAI_API_KEY_RAW
else:
	OPENAI_API_KEY = _OPENAI_API_KEY_RAW or GITHUB_MODELS_TOKEN  # overrides Azure path when set

MODEL_PROVIDER = os.environ.get("DVD_MODEL_PROVIDER", "openai").strip().lower()
LOCAL_EMBEDDING_MODEL_NAME = os.environ.get("DVD_LOCAL_EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

AOAI_CAPTION_VLM_ENDPOINT_LIST = [""]
AOAI_CAPTION_VLM_MODEL_NAME = os.environ.get("AOAI_CAPTION_VLM_MODEL_NAME", "gpt-4.1-mini")

AOAI_ORCHESTRATOR_LLM_ENDPOINT_LIST = [""]
AOAI_ORCHESTRATOR_LLM_MODEL_NAME = os.environ.get("AOAI_ORCHESTRATOR_LLM_MODEL_NAME", "o3")

AOAI_TOOL_VLM_ENDPOINT_LIST = [""]
AOAI_TOOL_VLM_MODEL_NAME = os.environ.get("AOAI_TOOL_VLM_MODEL_NAME", "gpt-4.1-mini")
AOAI_TOOL_VLM_MAX_FRAME_NUM = 50

AOAI_EMBEDDING_RESOURCE_LIST = [""]
AOAI_EMBEDDING_LARGE_MODEL_NAME = os.environ.get("AOAI_EMBEDDING_LARGE_MODEL_NAME", "text-embedding-3-large")
AOAI_EMBEDDING_LARGE_DIM = int(os.environ.get("AOAI_EMBEDDING_LARGE_DIM", "3072"))
EMBEDDING_WORKERS = int(os.environ.get("DVD_EMBEDDING_WORKERS", "1"))

# ------------------ agent and tool setting ------------------ #
LITE_MODE = True # if True, only leverage srt subtitle, no pixel downloaded or pixel captioning
GLOBAL_BROWSE_TOPK = int(os.environ.get("DVD_GLOBAL_BROWSE_TOPK", "80"))
OVERWRITE_CLIP_SEARCH_TOPK = 0 # 0 means no overwrite and let agent decide

SINGLE_CHOICE_QA = True  # Design for benchmark test. If True, the agent will only return options for single-choice questions.
MAX_ITERATIONS = 3  # Maximum number of iterations for the agent to run

# ------------------ memory extension configuration ------------------ #
MEMORY_ENABLED = os.environ.get("DVD_MEMORY_ENABLED", "false").lower() == "true"
EPISODIC_MEMORY_ENABLED = os.environ.get("DVD_EPISODIC_MEMORY_ENABLED", "false").lower() == "true"
PATTERN_LEARNING_ENABLED = os.environ.get("DVD_PATTERN_LEARNING_ENABLED", "false").lower() == "true"
KNOWLEDGE_GRAPH_ENABLED = os.environ.get("DVD_KNOWLEDGE_GRAPH_ENABLED", "false").lower() == "true"

MEMORY_EXACT_THRESHOLD = float(os.environ.get("DVD_MEMORY_EXACT_THRESHOLD", "0.95"))
MEMORY_SIMILAR_THRESHOLD = float(os.environ.get("DVD_MEMORY_SIMILAR_THRESHOLD", "0.75"))
MEMORY_FAISS_INDEX_PATH = os.environ.get("DVD_MEMORY_FAISS_INDEX_PATH", "./video_database/memory/faiss.index")
MEMORY_METADATA_PATH = os.environ.get("DVD_MEMORY_METADATA_PATH", "./video_database/memory/episodes.jsonl")

PATTERN_MIN_SUPPORT = int(os.environ.get("DVD_PATTERN_MIN_SUPPORT", "10"))
KNOWLEDGE_GRAPH_CONFIDENCE_THRESHOLD = float(os.environ.get("DVD_KNOWLEDGE_GRAPH_CONFIDENCE_THRESHOLD", "0.8"))
METRICS_OUTPUT_PATH = os.environ.get("DVD_METRICS_OUTPUT_PATH", "./video_database/memory/metrics.jsonl")