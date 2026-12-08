"""
check_setup.py  --  run this FIRST on any new machine. Makes 2-3 small API calls.

Checks:
  1. required Python packages import
  2. .env exists and holds NVIDIA_API_KEY
  3. the prompt instructions contain no placeholder text (Bug 2 guard)
  4. one live call with reasoning OFF (enable_thinking=False): does the reply
     contain the FINAL_POST: marker, and is it short?
  5. the same call WITHOUT the flag, for comparison -- a small A/B test of
     whether the reasoning switch actually changes this model's output.

Usage:
    python check_setup.py
"""

import importlib
import os
import sys

print("1. Packages")
missing = []
for pkg in ["openai", "networkx", "dotenv", "matplotlib", "pyvis", "pandas", "numpy",
            "statsmodels", "scipy", "sklearn"]:
    try:
        importlib.import_module(pkg)
    except ImportError:
        missing.append(pkg)
print("   OK" if not missing else f"   MISSING: {missing}  ->  pip install -r requirements.txt")

print("2. .env / API key")
if not os.path.exists(".env"):
    print("   No .env file in this folder. Copy .env.example to .env and paste your key.")
    if os.path.exists(".env.txt"):
        print("   Found .env.txt -- rename it to exactly .env")
    sys.exit(1)
from config import NVIDIA_API_KEY, MODEL_NAME, FINAL_POST_MARKER, validate_config  # noqa: E402
if not NVIDIA_API_KEY:
    print("   .env exists but NVIDIA_API_KEY is empty.")
    sys.exit(1)
print(f"   key found (starts with {NVIDIA_API_KEY[:6]}...), model = {MODEL_NAME}")
validate_config()

print("3. Prompt placeholder check")
from prompt_builder import find_placeholder_leaks  # noqa: E402
leaks = find_placeholder_leaks()
print("   OK" if not leaks else f"   FOUND {leaks} -- fix prompt_builder.py before running")

print("4-5. Live calls")
from gemini_client import generate_text, extract_final_post, FatalAPIError  # noqa: E402
test_prompt = (f"Give your one-sentence opinion on whether pineapple belongs on pizza. "
               f"Reply with a single line that begins with {FINAL_POST_MARKER}")
try:
    for label, flag in (("reasoning OFF (enable_thinking=False)", True), ("no flag", False)):
        raw = generate_text(test_prompt, max_output_tokens=600, temperature=1.0, use_extra_body=flag)
        post = extract_final_post(raw)
        print(f"   [{label}] raw length {len(raw)} chars, marker found: {FINAL_POST_MARKER in raw}")
        print(f"      extracted post: {post[:120]!r}")
except FatalAPIError as e:
    print(f"   FAILED: {e}")
    sys.exit(1)
print("\nIf the 'reasoning OFF' reply is short and has the marker, the setup is good.")
print("Next: python topic_check.py   (choose a topic the model argues from BOTH sides)")
print("then: python db_setup.py")
