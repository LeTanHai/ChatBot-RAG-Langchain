"""Test which embedding models are available on the custom endpoint."""
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("BASE_URL")

# Try different embedding models
models_to_test = [
    "text-embedding-ada-002",
    "text-embedding-3-small", 
    "text-embedding-3-large",
    "text-embedding-ada",
    "embedding-ada-002",
]

print(f"Testing embedding models on: {base_url}\n")

for model in models_to_test:
    try:
        print(f"Testing {model}...", end=" ")
        embeddings = OpenAIEmbeddings(
            model=model,
            api_key=api_key,
            base_url=base_url
        )
        result = embeddings.embed_query("test")
        print(f"✅ Works! (vector dim: {len(result)})")
    except Exception as e:
        error_msg = str(e)
        if "400" in error_msg or "model" in error_msg.lower():
            print(f"❌ Not supported")
        else:
            print(f"❌ Error: {error_msg[:100]}")

print("\nRun this script to find which embedding model works with your endpoint.")
