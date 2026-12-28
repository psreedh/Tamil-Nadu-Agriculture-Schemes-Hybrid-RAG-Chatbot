import os
from pathlib import Path
from urllib.parse import urlparse
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)

# Change these for future projects
SOURCE_URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html#cs"
ALLOWED_DOMAIN = "agritech.tnau.ac.in"
OUTPUT_MD = BASE_DIR / "data" / "processed" / "tn_agri_schemes.md"

# Basic safety checks
REQUEST_TIMEOUT = 15
MAX_BYTES = 5 * 1024 * 1024

# Keys loaded from environment only
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

FAISS_DIR = BASE_DIR / "data" / "faiss_index"
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

GRAPH_EXTRACTED_JSON = BASE_DIR / "data" / "graph" / "schemes_extracted.json"
GRAPH_NX_JSON = BASE_DIR / "data" / "graph" / "schemes_networkx.json"
CHAT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

ENTITY_TYPES = [
    "Scheme",
    "Crop",
    "SubsidyOrIncentive",
    "EligibilityRule",
    "ImplementingOfficial",
    "Department",
]

RELATION_TYPES = [
    "TARGETS_CROP",
    "PROVIDES_SUBSIDY",
    "REQUIRES_ELIGIBILITY",
    "ADMINISTERED_BY",
    "PART_OF_DEPARTMENT",
]

ENABLE_WEB_FALLBACK = os.getenv("ENABLE_WEB_FALLBACK", "true").lower() == "true"
WEB_FALLBACK_MAX_DISTANCE = float(os.getenv("WEB_FALLBACK_MAX_DISTANCE", "0.80"))
WEB_SEARCH_PROVIDER = os.getenv("WEB_SEARCH_PROVIDER", "tavily").strip().lower()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
WEB_SEARCH_TIMEOUT = int(os.getenv("WEB_SEARCH_TIMEOUT", "10"))
WEB_SEARCH_MAX_RESULTS = int(os.getenv("WEB_SEARCH_MAX_RESULTS", "4"))

def is_safe_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return parsed.scheme in {"http", "https"} and (
        host == ALLOWED_DOMAIN or host.endswith(f".{ALLOWED_DOMAIN}")
    )


def has_neo4j() -> bool:
    return bool(NEO4J_URI and NEO4J_USERNAME and NEO4J_PASSWORD)