import os
import shutil

SOFFICE_PATH = (
    os.getenv("SOFFICE_PATH")
    or shutil.which("soffice")
    or r"C:\Program Files\LibreOffice\program\soffice.exe"  # address of LibreOffice on Windows
)
CHUNK_SIZE_WORDS = 200
CHUNK_OVERLAP_WORDS = 30
