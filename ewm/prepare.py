"""Download missing inputs or check that the expected files are present locally."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())
ENCODERS = {"qatd": ["t5-small"], "talkmoves": ["distilbert", "roberta-base"], "mooccubex": []}


def needs_download(path, offline):
    if path.is_file():
        return False
    if path.exists():
        raise IsADirectoryError(path)
    if offline:
        raise FileNotFoundError(path)
    return True


def raw_file(root, source, offline):
    dest = root / "raw" / source["file"]
    if needs_download(dest, offline):
        dest.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=dest.parent) as temp:
            path = Path(temp) / dest.name
            with urlopen(source["url"], timeout=120) as response, path.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1 << 20)
            path.rename(dest)
    print("Available", dest, flush=True)


def backbone(root, name, offline):
    source = SOURCES[name]
    dest = root / "models" / name
    for filename in source["files"]:
        if needs_download(dest / filename, offline):
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                repo_id=source["repo"],
                revision=source["revision"],
                filename=filename,
                local_dir=dest,
            )
    print("Available", dest, flush=True)


def prepare(args):
    tasks = ENCODERS if args.task == "all" else [args.task]
    for task in tasks:
        raw_file(args.data, SOURCES[task], args.offline)
        for name in ENCODERS[task]:
            backbone(args.data, name, args.offline)
