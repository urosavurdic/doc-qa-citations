import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(__file__).parent.parent / "data"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-5.4-mini")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-5.5")
TOP_K = 8
MAX_HISTORY_TURNS = 3

SOFFICE_PATH = (
    os.getenv("SOFFICE_PATH")
    or shutil.which("soffice")
    or r"C:\Program Files\LibreOffice\program\soffice.exe"  # address of LibreOffice on Windows
)
CHUNK_SIZE_WORDS = 200
CHUNK_OVERLAP_WORDS = 30
