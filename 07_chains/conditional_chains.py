import os, time, requests
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("NVIDIA_API_KEY")
if not key:
    raise SystemExit("NVIDIA_API_KEY not found in .env")

base = "https://integrate.api.nvidia.com/v1"
headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

ids = [m["id"] for m in requests.get(f"{base}/models", headers=headers, timeout=30).json()["data"]]
skip = ("embed", "rerank", "guard", "reward", "clip", "parse", "safety", "retriev", "topic-control", "gliner", "starcoder")
ids = [i for i in ids if not any(s in i.lower() for s in skip)]
print(f"Testing {len(ids)} models...\n")

working = []
for model_id in ids:
    try:
        r = requests.post(
            f"{base}/chat/completions",
            headers=headers,
            json={"model": model_id, "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 8},
            timeout=25,
        )
        if r.status_code == 200:
            print("WORKS :", model_id)
            working.append(model_id)
        else:
            print(f"failed: {model_id} -> {r.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"skipped: {model_id} -> {type(e).__name__}")
    time.sleep(1.6)

with open("working_models.txt", "w") as f:
    f.write("\n".join(working))
print("\nSaved", len(working), "working models to working_models.txt")