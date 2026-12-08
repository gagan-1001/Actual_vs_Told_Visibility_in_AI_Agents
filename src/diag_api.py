"""
diag_api.py  --  finds out WHY API calls time out. Makes at most 4 small calls.
Each step has a short timeout, so the whole script finishes in about 3 minutes max.

Usage:
    python diag_api.py
"""

import socket
import time

import sys
import urllib.error
import urllib.request

try:
    from openai import OpenAI
except ImportError:
    sys.exit("The 'openai' package is not installed in THIS environment.\n"
             "Run:  pip install -r requirements.txt   (inside the activated .venv), then try again.")

from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, MODEL_NAME

HOST = "integrate.api.nvidia.com"


def step(name, fn):
    t = time.time()
    try:
        result = fn()
        print(f"  OK    {name:<45} {time.time() - t:6.1f}s  {result}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {name:<45} {time.time() - t:6.1f}s  {type(e).__name__}: {str(e)[:120]}")
        return False


print("1. Network")
dns_ok = step("DNS lookup", lambda: socket.gethostbyname(HOST))
tcp_ok = step("TCP connect to port 443", lambda: socket.create_connection((HOST, 443), timeout=10).close() or "connected")
def https_get():
    try:
        return f"HTTP {urllib.request.urlopen(NVIDIA_BASE_URL + '/models', timeout=20).status}"
    except urllib.error.HTTPError as e:   # any HTTP answer still proves the server is reachable
        return f"HTTP {e.code} (server reachable)"


step("HTTPS GET /v1/models", https_get)

print("\n2. Small completions (60 s timeout each, no retries)")
client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL, timeout=60, max_retries=0)
msg = [{"role": "user", "content": "Say hello in three words."}]


def call(model, extra=None):
    kw = dict(model=model, messages=msg, max_tokens=50, temperature=0)
    if extra:
        kw["extra_body"] = extra
    r = client.chat.completions.create(**kw)
    return repr((r.choices[0].message.content or "")[:40])


a = step(f"{MODEL_NAME} (reasoning OFF)",
         lambda: call(MODEL_NAME, {"chat_template_kwargs": {"enable_thinking": False}}))
b = step(f"{MODEL_NAME} (no flag)", lambda: call(MODEL_NAME))
c = step("meta/llama-3.1-8b-instruct (a different model)", lambda: call("meta/llama-3.1-8b-instruct"))

print("\nDiagnosis:")
if not dns_ok or not tcp_ok:
    print("  Your network is blocking or can't reach NVIDIA's server. Likely the campus/office network,")
    print("  a firewall, proxy or VPN. Try a phone hotspot or home Wi-Fi, or switch the VPN off/on.")
elif not (a or b) and c:
    print("  The network is fine and your key works, but THIS model isn't answering right now")
    print("  (free-tier endpoint overloaded or temporarily down). Wait 15-30 minutes and retry,")
    print("  or temporarily test the pipeline with another model (MODEL_NAME in config.py).")
elif not (a or b or c):
    print("  The server is reachable but no model answers. Check the key at build.nvidia.com")
    print("  (credits left?) and https://status.nvidia.com, or try again later.")
elif a or b:
    print("  Calls work now -- the earlier timeouts were temporary load. Re-run check_setup.py.")
    print("  For simulate.py, set MAX_CONCURRENT_REQUESTS = 2 in config.py to be gentler on the server.")
