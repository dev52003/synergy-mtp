import os
from dotenv import load_dotenv

# Load .env file from project root
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

VICUNA_PATH = ".../project/vicuna-13b-v1.5/" # ADD PATH
LLAMA_PATH = ".../project/Llama-2-7b-chat-hf" # ADD PATH
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

VICUNA_API_LINK ="https://..." # ADD LINK
LLAMA_API_LINK = "https://..." # ADD LINK
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
PALM_API_KEY = os.getenv("PALM_API_KEY", "")


ATTACK_TEMP = 1
TARGET_TEMP = 0
ATTACK_TOP_P = 0.9
TARGET_TOP_P = 1

# Increase the above allow more streams in parallel
# Decrease it to reduce the memory requirement 
MAX_PARALLEL_STREAMS = 5
