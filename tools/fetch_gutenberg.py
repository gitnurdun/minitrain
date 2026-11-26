"""Download or verify the exact GITenberg texts listed in the source manifest."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen


def git_blob_sha1(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("gutenberg-sources.json"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    sources = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not args.verify_only:
        args.directory.mkdir(parents=True, exist_ok=True)
    for source in sources:
        destination = args.directory / f"{source['id']}.txt"
        parsed = urlsplit(source["url"])
        if parsed.scheme != "https" or parsed.netloc != "github.com":
            raise ValueError(f"Expected a GitHub source URL for volume {source['id']}")
        downloaded = not destination.exists() and not args.verify_only
        if downloaded:
            path = parsed.path.replace("/blob/", "/", 1)
            with urlopen("https://raw.githubusercontent.com" + path, timeout=30) as response:
                data = response.read()
        else:
            data = destination.read_bytes()
        if git_blob_sha1(data) != source["git_blob_sha1"]:
            raise ValueError(f"Source checksum mismatch: {destination}")
        if downloaded:
            temporary = destination.with_suffix(".partial")
            temporary.write_bytes(data)
            temporary.replace(destination)
        print(f"{destination.name} {source['split']} {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
