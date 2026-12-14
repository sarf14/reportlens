"""Deploy the ReportLens Streamlit UI to a Hugging Face Space (synthetic corpus, no real PDFs).

    HF_TOKEN=hf_xxx python deploy/push_space.py --name reportlens

Needs a write-scoped token from https://huggingface.co/settings/tokens. Uploads only the
files the Space needs; real reports and the built index are never included.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="reportlens", help="Space repo name")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    args = ap.parse_args()
    if not args.token:
        print("Set HF_TOKEN (write-scoped) or pass --token.", file=sys.stderr)
        return 1

    from huggingface_hub import HfApi

    api = HfApi(token=args.token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.name}"
    # Streamlit is run via the Docker SDK (HF no longer has a native streamlit SDK).
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    print(f"Space: https://huggingface.co/spaces/{repo_id}")

    # Renamed single files first.
    for src, dst in [("app.py", "app.py"), ("deploy/requirements.txt", "requirements.txt"),
                     ("deploy/space_README.md", "README.md"), ("deploy/Dockerfile.space", "Dockerfile"),
                     ("evals/corpus.py", "evals/corpus.py")]:
        api.upload_file(path_or_fileobj=str(ROOT / src), path_in_repo=dst, repo_id=repo_id, repo_type="space")

    # The package (no caches, no data).
    api.upload_folder(folder_path=str(ROOT / "reportlens"), path_in_repo="reportlens", repo_id=repo_id,
                      repo_type="space", ignore_patterns=["__pycache__/*", "*.pyc"])
    print("Uploaded. The Space will build and start automatically.")
    print(f"Open: https://huggingface.co/spaces/{repo_id}")
    print("To enable the Ask tab, add LLM_API_KEY / LLM_BASE_URL / LLM_MODEL as Space secrets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
