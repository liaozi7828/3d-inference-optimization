import argparse
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description="Generate and download one GLB from the mesh service")
    parser.add_argument("image", type=Path, nargs="?", default=Path("assets/reference.png"))
    parser.add_argument("--output", type=Path, default=Path("runs/client.glb"))
    parser.add_argument("--url", default="http://127.0.0.1:18200")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    request = Request(args.url + "/generate", headers={"Content-Type": "application/json"},
                      data=json.dumps({"image_base64": base64.b64encode(args.image.read_bytes()).decode(),
                                       "seed": args.seed}).encode())
    with urlopen(request, timeout=90) as response:
        result = json.load(response)
    with urlopen(args.url + result["asset"], timeout=15) as response:
        data = response.read()
    if data[:4] != b"glTF":
        raise ValueError("Service returned invalid GLB data")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    print(json.dumps({**result, "saved_to": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
