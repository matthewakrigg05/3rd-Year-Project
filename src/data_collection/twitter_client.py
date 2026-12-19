import os
from dotenv import load_dotenv
from pathlib import Path
from urllib.parse import quote_plus
import requests

# Load .env from project root
env_path = Path(__file__).parent.parent.parent / '.env'
load_dotenv(dotenv_path=str(env_path))

class TwitterClient:
    def __init__(self):
        provider = os.getenv("TWITTER_SEARCH_PROVIDER", "twitterapi").strip().lower()
        if provider == "blipbird":
            host, key_name = "https://api.blipbird.com", "BLIPBIRD_API_KEY"
        elif provider == "twitterapi":
            host, key_name = "https://api.twitterapi.io", "API_KEY"
        else:
            raise ValueError("Unknown TWITTER_SEARCH_PROVIDER")

        self.url = f"{host}/twitter/tweet/advanced_search?query="
        api_key = os.getenv(key_name, "").strip()
        if not api_key:
            raise ValueError(f"{key_name} not found in environment variables")
        self.headers = {"X-API-Key": api_key}

    def fetch_tweets(self, query: str) -> dict:
        full_url = f"{self.url}{quote_plus(query)}"
        response = requests.get(full_url, headers=self.headers, timeout=20, allow_redirects=False)
        response.raise_for_status()
        return response.json()
