"""Download or verify puzzle data, frozen checkpoints, and prepared probe inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.parse import quote
from urllib.request import urlopen


PARTITIONS = ("train", "test", "identifiers", "balanced held-out indices")
PROFILES = {
    "partitions": PARTITIONS,
    "outer-first": (*PARTITIONS, "historical train outer", "historical held-out outer, balanced"),
    "outer-post": (*PARTITIONS, "post-update train outer", "post-update held-out outer",
                   "post-update held-out outer, balanced"),
    "inner": (*PARTITIONS, "train inner", "held-out inner, balanced"),
}


def transfer(source, destination=None):
    digest = hashlib.sha256()
    size = 0
    while chunk := source.read(8 * 1024 * 1024):
        digest.update(chunk)
        size += len(chunk)
        if destination is not None:
            destination.write(chunk)
    return size, digest.hexdigest()


def verify(path, size, digest, asset):
    if ("bytes" in asset and size != asset["bytes"]) or digest != asset["sha256"]:
        raise ValueError(f"Checksum or file size differs from the manifest for {path}")


def fetch(path, source, asset, *, check):
    if path.is_file():
        with path.open("rb") as stream:
            verify(path, *transfer(stream), asset)
        print(f"Verified {path}", flush=True)
        return

    if check:
        raise FileNotFoundError(f"Missing {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching {path}", flush=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".download-", delete=False) as output:
        temporary = Path(output.name)
    try:
        stream = source.open("rb") if isinstance(source, Path) else urlopen(source, timeout=60)
        with stream, temporary.open("wb") as file:
            verify(path, *transfer(stream, file), asset)
        if path.exists():
            with path.open("rb") as stream:
                verify(path, *transfer(stream), asset)
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["arc", "sudoku"])
    parser.add_argument("--kind", choices=["raw", "checkpoint", "prepared"], default="prepared")
    parser.add_argument("--profile", choices=["all", *PROFILES], default="all", help="Prepared input subset")
    parser.add_argument("--source", help="HTTPS base URL or local data directory for prepared inputs")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--manifest", type=Path, default=Path("config/assets.json"))
    parser.add_argument("--check", action="store_true", help="Verify existing files without downloading")
    args = parser.parse_args()
    try:
        assets = json.loads(args.manifest.read_text(encoding="utf-8"))[args.task]
        if args.kind == "raw":
            for entry in assets["raw"]:
                fetch(args.data_root / entry["path"], entry["url"], entry, check=args.check)
        elif args.kind == "checkpoint":
            entry = assets["checkpoint"]
            name = entry["file"]
            url = f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/{quote(name)}"
            fetch(args.checkpoint_dir / name, url, entry, check=args.check)
        else:
            source = args.source or assets.get("prepared_base_url")
            if not args.check and not source:
                parser.error("Prepared inputs require --source with a release URL or an existing data directory. Use --kind raw for public benchmark inputs.")
            inputs = assets["inputs"]
            for key in PROFILES.get(args.profile, inputs):
                group = inputs[key]
                for entry in group if isinstance(group, list) else [group]:
                    relative = Path(entry["path"]).relative_to("data")
                    if ".." in relative.parts:
                        raise ValueError(f"Invalid asset path: {relative}")
                    origin = None
                    if source:
                        if source.startswith("https://"):
                            origin = f"{source.rstrip('/')}/{quote(relative.as_posix())}"
                        else:
                            origin = Path(source) / relative
                    fetch(args.data_root / relative, origin, entry, check=args.check)
    except (OSError, ValueError) as error:
        parser.exit(1, f"trm-probes data fetch: {error}\n")


if __name__ == "__main__":
    main()
