"""
test_models.py  --  lists the Nemotron models your key can see and tests them.
The key is read from .env (never type it into a command).

Usage:
    python test_models.py                         (configured model + 3 others)
    python test_models.py MODEL_A MODEL_B ...     (test exactly these models)
"""

import sys
import time

from openai import OpenAI

from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, MODEL_NAME

client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL, timeout=60, max_retries=0)

models = sorted(m.id for m in client.models.list().data if "nemotron" in m.id.lower())
print(f"{len(models)} Nemotron models listed:")
for m in models:
    print("  ", m, "  <-- configured model" if m == MODEL_NAME else "")

# Test the configured model plus up to 3 others
to_test = sys.argv[1:] or [MODEL_NAME] + [m for m in models if m != MODEL_NAME][:3]
print("\nTesting (60 s timeout each):")
for m in to_test:
    t = time.time()
    try:
        r = client.chat.completions.create(model=m, max_tokens=30,
                                           messages=[{"role": "user", "content": "Say hi in 3 words."}])
        print(f"  OK    {m:<50} {time.time() - t:5.1f}s  {(r.choices[0].message.content or '')[:40]!r}")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {m:<50} {time.time() - t:5.1f}s  {type(e).__name__}: {str(e)[:90]}")
