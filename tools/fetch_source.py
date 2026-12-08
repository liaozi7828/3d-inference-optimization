import base64
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen


def fetch(commit, root):
    repo = "https://api.github.com/repos/Tencent-Hunyuan/Hunyuan3D-2"
    with urlopen(f"{repo}/git/trees/{commit}?recursive=1", timeout=20) as response:
        entries = json.load(response)["tree"]
    entries = [item for item in entries if item["type"] == "blob" and
               (item["path"].startswith("hy3dgen/shapegen/") or item["path"] in
                ("hy3dgen/__init__.py", "LICENSE", "NOTICE", "assets/example_images/004.png"))]

    def download(item):
        filename, digest = item["path"], item["sha"]
        target = root / filename

        def git_sha(data):
            return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

        if target.is_file() and git_sha(target.read_bytes()) == digest:
            return
        request = Request(f"{repo}/contents/{filename}?ref={commit}", headers={"Accept": "application/vnd.github.raw+json"})
        with urlopen(request, timeout=25) as response:
            data = response.read()
        if git_sha(data) != digest:
            data = base64.b64decode(json.loads(data)["content"])
            if git_sha(data) != digest:
                raise ValueError(f"Source hash mismatch for {filename}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(download, entries))


if __name__ == "__main__":
    fetch(sys.argv[1], Path(sys.argv[2]))
