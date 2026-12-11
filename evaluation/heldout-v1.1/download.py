"""Download the frozen sample's booklets from the Federal Chancellery."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

out = Path(__file__).resolve().parent
root = out / "booklets"
root.mkdir(exist_ok=True)


def fetch(item):
    name, url = item
    target = root / name
    if target.exists():
        return
    data = subprocess.check_output(["curl", "-fsSL", "--retry-all-errors", "--retry", "2", url])
    if not data.startswith(b"%PDF"):
        raise ValueError(f"Expected a PDF for {name}")
    temporary = target.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(target)


urls = json.loads((out / "booklets.json").read_text())
with ThreadPoolExecutor(max_workers=5) as pool:
    list(pool.map(fetch, urls.items()))
print(f"{len(urls)} PDFs ready")
