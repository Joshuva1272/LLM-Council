import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

print("RAW KEY:", repr(os.getenv("GEMINI_API_KEY")))

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

resp = client.models.generate_content(
    model="gemini-1.5-flash",
    contents="Say OK"
)

print(resp.text)
