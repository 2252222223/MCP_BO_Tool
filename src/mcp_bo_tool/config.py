# BASE_URL = "http://localhost:8080"
BASE_URL = "https://47.99.180.80/bo"
MCP_PORT = 8080
DOWNLOAD_URL = "./trained_models"
from pathlib import Path


def get_download_url(path:str):
    return f"{BASE_URL}/download/file/{Path(path).relative_to(DOWNLOAD_URL).as_posix()}"

def get_static_url(path:str):
    return f"{BASE_URL}/static/{Path(path).relative_to(DOWNLOAD_URL).as_posix()}"