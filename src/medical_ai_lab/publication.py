"""Local durable staging and bounded retries."""
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from .uci_source import sha256


def retry_io(operation, *, attempts=8, delay=0.05):
    for attempt in range(attempts):
        try:
            return operation()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            sleep(min(0.35, delay * (attempt + 1)))


def sync_file(path):
    with path.open("r+b") as stream:
        stream.flush()
        os.fsync(stream.fileno())


def fingerprints(root):
    return {p.relative_to(root).as_posix(): sha256(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


@contextmanager
def stage_directory(target: Path):
    if target.exists():
        raise FileExistsError(f"Immutable artifact already exists: {target.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".staging-", dir=target.parent) as temporary:
        stage = Path(temporary) / "payload"
        stage.mkdir()
        yield stage
        for file in stage.rglob("*"):
            if file.is_file():
                retry_io(lambda: sync_file(file))

        def publish():
            if target.exists():
                raise FileExistsError(f"Artifact already published: {target.name}")
            stage.rename(target)

        retry_io(publish)
