from dotenv import load_dotenv
import os
load_dotenv()
api_key = os.getenv("openai_api_key")
print(api_key)
base_url = os.getenv("base_url")
print(base_url)