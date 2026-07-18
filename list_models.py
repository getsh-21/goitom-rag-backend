"""
list_models.py
============================================================
One-off diagnostic script: asks the Gemini API which models
your specific API key can actually access right now, and which
of those support generateContent (chat) vs embedContent
(embeddings). Run this whenever a model name stops working —
it's more reliable than searching docs, since availability
varies by account/key and changes frequently.
============================================================
"""

import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

print("Models available to this API key:\n")
for model in genai.list_models():
    methods = model.supported_generation_methods
    print(f"{model.name}")
    print(f"  supports: {methods}")
    print()