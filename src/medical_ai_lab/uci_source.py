"""Immutable local acquisition of the official UCI diabetes archive."""
from __future__ import annotations

import hashlib
import json
import shutil
import stat
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .core import DATA, authorize, write_json

DATASET = "Diabetes 130-US Hospitals for Years 1999–2008"
PAGE = "https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008"
URL = ("https://archive.ics.uci.edu/static/public/296/"
       "diabetes%2B130-us%2Bhospitals%2Bfor%2Byears%2B1999-2008.zip")
CITATION = "Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). UCI Machine Learning Repository."
PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC3996476/"
LICENSE = "CC BY 4.0"
RAW = DATA / "raw" / "uci_diabetes_130"
ARCHIVE = "uci_diabetes_130.zip"
ENCOUNTERS = "diabetic_data.csv"
MAPPING = "IDS_mapping.csv"
FILES = (ARCHIVE, ENCOUNTERS, MAPPING)
LIMIT = 64 * 1024 * 1024


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_record(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": sha256(path)}


def verify(directory: Path = RAW) -> dict:
    manifest = json.loads((directory / "data_manifest.json").read_text(encoding="utf-8"))
    if manifest["requested_url"] != URL or not official_archive(manifest["actual_url"]):
        raise ValueError("Unexpected source URL in local manifest")
    if set(manifest["files"]) != set(FILES):
        raise ValueError("Unexpected file inventory in local manifest")
    actual = {name: file_record(directory / name) for name in FILES}
    if actual != manifest["files"]:
        raise ValueError("UCI raw file size or SHA-256 differs from acquisition manifest")
    return manifest


def official_archive(url: str) -> bool:
    parts = urlparse(url)
    return (parts.scheme == "https" and parts.hostname == "archive.ics.uci.edu"
            and parts.path.startswith("/static/public/296/") and parts.path.endswith(".zip"))


def unpack(archive: Path, target: Path) -> dict:
    with ZipFile(archive) as package:
        matches = {}
        for member in package.infolist():
            name = member.filename
            if name.casefold() in {ENCOUNTERS.casefold(), MAPPING.casefold()}:
                key = name.casefold()
                if key in matches or member.file_size > LIMIT:
                    raise ValueError(f"Ambiguous or oversized UCI archive member: {name}")
                matches[key] = member
        if len(matches) != 2:
            raise ValueError("Official archive does not contain both expected CSV files")
        bad = package.testzip()
        if bad:
            raise ValueError("ZIP CRC check failed")
        names = {}
        for name in (ENCOUNTERS, MAPPING):
            member = matches[name.casefold()]
            with package.open(member) as source, (target / name).open("xb") as destination:
                shutil.copyfileobj(source, destination)
            names[name] = member.filename
        return names


def acquire(directory: Path = RAW) -> dict:
    authorize(scope="official_audit", operation="acquire")
    if directory.exists():
        return verify(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".uci-download-", dir=directory.parent) as scratch:
        stage = Path(scratch) / "staged"
        stage.mkdir()
        request = Request(URL, headers={"User-Agent": "Medical-AI-Lab/Phase-1"})
        with urlopen(request, timeout=45) as response:
            actual_url = response.geturl()
            if not official_archive(actual_url):
                raise ValueError(f"Unexpected redirect from official UCI source: {actual_url}")
            payload = response.read(LIMIT + 1)
            if not payload or len(payload) > LIMIT:
                raise ValueError("Official archive is empty or exceeds download limit")
            response_headers = {key: response.headers[key] for key in (
                "Content-Length", "Content-Type", "Last-Modified", "ETag",
            ) if key in response.headers}
        (stage / ARCHIVE).write_bytes(payload)
        members = unpack(stage / ARCHIVE, stage)
        manifest = {
            "dataset": DATASET, "dataset_id": 296, "source_page": PAGE,
            "requested_url": URL, "actual_url": actual_url,
            "downloaded_at_utc": datetime.now(UTC).isoformat(),
            "license": LICENSE, "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "dataset_doi": "https://doi.org/10.24432/C5230J", "paper_doi": "10.1155/2014/781670",
            "citation": CITATION, "official_sha256": None, "zip_crc_checked": True,
            "http_headers": response_headers, "original_member_names": members,
            "files": {name: file_record(stage / name) for name in FILES},
        }
        write_json(stage / "data_manifest.json", manifest)
        write_json(stage / "RAW_DATA_SHA256.json", manifest["files"])
        try:
            stage.rename(directory)
        except FileExistsError:
            return verify(directory)
    for name in (*FILES, "data_manifest.json", "RAW_DATA_SHA256.json"):
        (directory / name).chmod(stat.S_IREAD)
    return verify(directory)
