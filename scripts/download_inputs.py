"""Download the public inputs (Azure LLM inference traces and Qwen2.5 GGUF weights)
and check them against the SHA-256 hashes of the files used in Chapter 1.

    python scripts/download_inputs.py            # traces only (enough for the simulation)
    python scripts/download_inputs.py --models   # also the two GGUF models (~1.5 GB, for the benchmark)

If a URL has moved, download the file manually into the folder shown and run the
script again: existing files are only hash-checked, not downloaded again.
"""
import argparse, hashlib, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AZURE = "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/"
HF = "https://huggingface.co/Qwen/{repo}/resolve/main/{file}"
TRACES = [
    ("data/AzureLLMInferenceTrace_conv.csv", AZURE + "AzureLLMInferenceTrace_conv.csv",
     "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8"),
    ("data/AzureLLMInferenceTrace_code.csv", AZURE + "AzureLLMInferenceTrace_code.csv",
     "54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6"),
]
MODELS = [
    ("models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
     HF.format(repo="Qwen2.5-0.5B-Instruct-GGUF", file="qwen2.5-0.5b-instruct-q4_k_m.gguf"),
     "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"),
    ("models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
     HF.format(repo="Qwen2.5-1.5B-Instruct-GGUF", file="qwen2.5-1.5b-instruct-q4_k_m.gguf"),
     "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def fetch(rel, url, expected):
    path = ROOT / rel
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)
    got = sha256(path)
    ok = got == expected
    print(f"{'OK      ' if ok else 'MISMATCH'} {rel}" + ("" if ok else f"\n  expected {expected}\n  got      {got}"))
    return ok

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", action="store_true", help="also download the GGUF model files")
    a = ap.parse_args()
    items = TRACES + (MODELS if a.models else [])
    results = [fetch(*item) for item in items]
    if not all(results):
        sys.exit("A file differs from the one used in the chapter; results may not reproduce exactly.")
