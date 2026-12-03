from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MODEL = "gpt-6-luna"
# Reasoning models need reasoning_effort="none" to call tools in Chat Completions.
# Models that are not listed get no reasoning_effort (gpt-4o rejects this parameter).
REASONING_EFFORT = {"gpt-6-luna": "none"}

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
JOB_PDF = DATA_DIR / "Python Developer Job Description.pdf"
CHROMA_DIR = DATA_DIR / "chroma_db"

EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "job_description"

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
# the snapshot of the Hugging Face Hub the adapter was trained on: a later update of the model does not change it
BASE_MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
EXIT_ADAPTER_DIR = ROOT / "models" / "exit_advisor_lora"
PROCESSED_DIR = DATA_DIR / "processed"
CONVERSATIONS_FILE = DATA_DIR / "sms_conversations.json"

# the interview calendar: the Schedule table of the course's db_Tech.sql, built in SQLite (app/tools/calendar_tools.py)
DB_FILE = DATA_DIR / "tech.db"
POSITION = "Python Dev"   # the position whose slots are searched and booked

# OPENAI_API_KEY comes from the .env file, never from the code. Every agent imports this module, so it is loaded once.
load_dotenv(ROOT / ".env")
