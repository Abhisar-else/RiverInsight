#!/usr/bin/env python3
"""Download the raw water-quality datasets for RiverInsight (sources 1-4 of the checklist).

    India CWC (Andhra Pradesh) | USA Water Quality Portal | GEMStat (GFQA v3) | GRQA (v1.4)

Landsat and TerraClimate are NOT downloads: they are per-sample extractions that need the
combined samples table, so this script does not touch them.

Run from the repository root. Files land in data/raw/ (already git-ignored):

    python download_data.py                    # everything
    python download_data.py --only cwc wqp     # some sources
    python download_data.py --skip grqa-data   # everything except the 1.2 GB GRQA archive
    python download_data.py --dry-run          # print what would be fetched, write nothing

Standard library only. Existing files are never overwritten, interrupted downloads resume,
and data/raw/download_manifest.json records URL, size and hashes for data_sources.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html as html_lib
import http.client
import json
import os
import re
import shutil
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

USER_AGENT = "RiverInsight-data-downloader/1.0"
CHUNK = 1 << 20
MB = 1_000_000
BACKOFF_SECONDS = 2.0  # base for exponential backoff between retries (tests set it to 0)

# Roots are module-level so tests can point them at a local server.
CWC_ROOT = "https://nwdp.nwic.gov.in"
WQP_ROOT = "https://www.waterqualitydata.us"
ZENODO_ROOT = "https://zenodo.org"

# ---------------------------------------------------------------------------------------
# Source registry. Everything below was read from the official pages (see data_sources.md).
# ---------------------------------------------------------------------------------------

# India CWC: kind -> (dataset id, portal page path). One dataset per parameter group,
# one CSV resource per state and period.
CWC_DATASETS = {
    "chemical": (
        "4e4c6fcc-6f5a-4a7f-822c-a101581e4767",
        "/en/dataset/surface-water-quality-manual-chemical-parameters-andhra-pradesh-central-water-commission-cwc",
    ),
    "physical": (
        "76963a16-8fce-4459-afd9-ffa6c2455396",
        "/en/dataset/surface-water-quality-manual-physical-parameters-central-water-commission-cwc",
    ),
}
# (kind, period, resource id, file name on the portal). Andhra Pradesh only, as in the checklist.
CWC_FILES = [
    ("chemical", "1961_2020", "d6389840-2b65-48a8-b29f-0ae3c2045d40",
     "swq_manual_chemical_parameters_cwc_ap_1961_2020.csv"),
    ("chemical", "2021_2025", "b984b7a9-958b-4d46-8f6d-02ccbc8afdcf",
     "swq_chemical_parameter_manual_cwc_ap_2021_2025.csv"),
    ("physical", "1961_2020", "a8b02547-0b97-4775-a0ce-3bc7f2c86fd6",
     "swq_manual_physical_parameters_cwc_ap_1961_2020.csv"),
    ("physical", "2021_2025", "3f8f798f-b3e0-4caa-a34e-6ba2ea4d7eb2",
     "swq_physical_parameter_manual_cwc_ap_2021_2025.csv"),
]
CWC_HEADER_TOKENS = {"chemical": ("alkalinity", "phosph"), "physical": ("conduct",)}

# USA Water Quality Portal (beta WQX3 services): defaults are one small state and the four targets.
WQP_CHARACTERISTICS = ["Alkalinity, total", "Specific conductance", "Orthophosphate", "Phosphorus"]
WQP_SITE_TYPES = ["Stream"]

# Zenodo records: target -> [(record id, file name, MD5 on the record page, approx bytes, kind)]
ZENODO = {
    "gemstat": [
        ("18459694", "GFQA_v3.zip", "00f3ea19ce529753977eb3aeb08fbc47", 201_300_000, "zip"),
    ],
    "grqa-info": [
        ("15335450", "README_v1.4.md", "743d10db044c002511ad05176494457e", 3_100, "text"),
        ("15335450", "GRQA_data_catalog_v1.4.pdf", "cd9862af059d58dbd5914ced3c56a539", 26_200_000, "pdf"),
        ("15335450", "GRQA_meta_v1.4.zip", "89b885c4657e37ca43dcd2f566610d02", 44_800_000, "zip"),
    ],
    "grqa-data": [
        ("15335450", "GRQA_data_v1.4.zip", "31617434a890b671f8f3a1eb342b2fbb", 1_200_000_000, "zip"),
    ],
}

TARGETS = ["cwc", "wqp", "gemstat", "grqa-info", "grqa-data"]
ALIASES = {"grqa": ["grqa-info", "grqa-data"]}
SUBDIR = {"cwc": "india_cwc", "wqp": "usa_wqp", "gemstat": "gemstat",
          "grqa-info": "grqa", "grqa-data": "grqa"}
DATASET_NAME = {"cwc": "India CWC", "wqp": "USA Water Quality Portal", "gemstat": "GEMStat",
                "grqa-info": "GRQA", "grqa-data": "GRQA"}
TRACKER_ORDER = ["India CWC", "USA Water Quality Portal", "GEMStat", "GRQA"]
LICENCE = {
    "cwc": "Not stated on the dataset page (portal has a Copyright Policy link); not checked",
    "wqp": "Not checked yet",
    "gemstat": "CC BY 4.0 (Zenodo record 18459694)",
    "grqa-info": "CC BY 4.0 (Zenodo record 15335450)",
    "grqa-data": "CC BY 4.0 (Zenodo record 15335450)",
}
RETRY_CODES = {408, 429, 500, 502, 503, 504}


# ---------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------

@dataclass
class Result:
    source: str          # target key: cwc, wqp, gemstat, grqa-info, grqa-data
    dataset: str         # tracker name
    local: str           # path relative to the output root (forward slashes)
    status: str = ""     # downloaded | present | failed
    url: str = ""
    source_name: str = ""
    size: int = 0
    md5: str = ""
    sha256: str = ""
    md5_expected: str = ""
    md5_verified: bool = False
    note: str = ""       # facts worth showing: columns, rows, archive contents
    message: str = ""    # why it failed, or a warning
    licence: str = ""
    fetched_at: str = ""
    host_error: bool = False  # network-level failure: other URLs on the same host will fail too

    @property
    def ok(self) -> bool:
        return self.status in ("downloaded", "present")


class Permanent(Exception):
    """A failure that retrying will not fix."""


class Retry(Exception):
    """A failure worth retrying: network hiccup, 5xx, truncated body."""


def say(message: str = "") -> None:
    try:
        print(message, flush=True)
    except UnicodeEncodeError:  # e.g. a Windows console showing text from a server's error page
        print(message.encode("ascii", "replace").decode("ascii"), flush=True)


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"


def free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def _md5():
    try:
        return hashlib.md5(usedforsecurity=False)
    except TypeError:  # Python < 3.9
        return hashlib.md5()


def hash_file(path: Path) -> tuple[str, str]:
    md5, sha = _md5(), hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def template(source: str, dest: Path, out: Path) -> Result:
    return Result(source=source, dataset=DATASET_NAME[source],
                  local=dest.relative_to(out).as_posix(), source_name=dest.name,
                  licence=LICENCE[source])


# ---------------------------------------------------------------------------------------
# Download engine
# ---------------------------------------------------------------------------------------

def _looks_like_html(head: bytes) -> bool:
    text = head.lstrip()[:2048].lower()
    return text.startswith((b"<!doctype html", b"<html", b"<head", b"<body")) or b"<html" in text[:512]


_MAGIC = {"zip": b"PK", "pdf": b"%PDF"}


def _check_head(kind: str, head: bytes) -> None:
    if not head:
        raise Permanent("the server returned an empty body (no matching records?)")
    if kind in _MAGIC and not head.startswith(_MAGIC[kind]):
        raise Permanent(f"expected a {kind} file but the response starts with {head[:24]!r}; "
                        "the host may be showing a login or error page")
    if kind in ("csv", "text") and _looks_like_html(head):
        raise Permanent("the server returned a web page instead of the file "
                        "(login, captcha or maintenance page?)")


def _range_start(header: str | None) -> int | None:
    match = re.match(r"\s*bytes\s+(\d+)-\d+/(?:\d+|\*)", header or "")
    return int(match.group(1)) if match else None


def _error_text(err: urllib.error.HTTPError) -> str:
    try:
        body = err.read(400).decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - best effort only
        return ""
    finally:
        err.close()
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body)).strip()[:200]


def _write(fh, data: bytes, part: Path) -> None:
    try:
        fh.write(data)
    except OSError as exc:
        raise Permanent(f"cannot write {part}: {exc}") from exc


def _download_once(url: str, part: Path, kind: str, timeout: int, resume: bool, label: str) -> None:
    offset = part.stat().st_size if (resume and part.exists()) else 0
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status == 204:
            raise Permanent("the server returned no content (HTTP 204): the query matched no records")
        mode = "wb"
        if offset:
            if status == 206:
                if _range_start(resp.headers.get("Content-Range")) != offset:
                    _unlink_quiet(part)
                    raise Retry("the server resumed at the wrong byte offset; restarting")
                mode = "ab"
            else:
                offset = 0  # the server ignored the Range header and sent the whole file
        length = resp.headers.get("Content-Length", "")
        expected = offset + int(length) if length.isdigit() else None
        head = b""
        if offset == 0:
            head = resp.read(8192)
            _check_head(kind, head)
        try:
            fh = open(part, mode)
        except OSError as exc:
            raise Permanent(f"cannot write {part}: {exc}") from exc
        written = offset
        tty = sys.stdout.isatty()
        last_print = time.monotonic()
        with fh:
            if head:
                _write(fh, head, part)
                written += len(head)
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                _write(fh, chunk, part)
                written += len(chunk)
                now = time.monotonic()
                if tty and now - last_print >= 0.5:
                    last_print = now
                    total = f" / {fmt_bytes(expected)}" if expected else ""
                    sys.stdout.write(f"\r  {label}: {fmt_bytes(written)}{total}    ")
                    sys.stdout.flush()
        if tty:
            sys.stdout.write("\r" + " " * 72 + "\r")
            sys.stdout.flush()
    if expected is not None and written != expected:
        raise Retry(f"incomplete download ({written} of {expected} bytes)")


def fetch(url: str, dest: Path, tmpl: Result, *, kind: str = "csv", expect_md5: str = "",
          expected_size: int = 0, resume: bool = True, timeout: int = 300, retries: int = 3) -> Result:
    """Download url to dest. Never overwrites an existing dest; resumes <dest>.part when it can."""
    result = replace(tmpl, url=url)
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        result.status, result.message = "failed", f"cannot create {dest.parent}: {exc}"
        return result

    if dest.exists():
        result.md5, result.sha256 = hash_file(dest)
        result.size = dest.stat().st_size
        if expect_md5:
            result.md5_expected = expect_md5
            result.md5_verified = result.md5 == expect_md5
            if not result.md5_verified:
                result.message = (f"WARNING: existing file has MD5 {result.md5}, the source page says "
                                  f"{expect_md5}. Left untouched; delete it to download again.")
        result.status = "present"
        return result

    part = dest.with_name(dest.name + ".part")
    if not resume:
        _unlink_quiet(part)

    if expected_size:
        have = part.stat().st_size if part.exists() else 0
        need = int(expected_size * 1.05) - have + 200 * MB
        free = free_bytes(dest.parent)
        if free < need:
            result.status = "failed"
            result.message = (f"not enough disk space: need about {fmt_bytes(need)}, "
                              f"{fmt_bytes(free)} free in {dest.parent}")
            return result

    last, host_level = "unknown error", False
    for attempt in range(1, retries + 1):
        wait = min(BACKOFF_SECONDS * 2 ** (attempt - 1), 30.0)
        host_level = False
        try:
            _download_once(url, part, kind, timeout, resume, dest.name)
            md5, sha = hash_file(part)
            if expect_md5 and md5 != expect_md5:
                _unlink_quiet(part)
                raise Retry(f"MD5 {md5} does not match the {expect_md5} published on the source page")
            result.md5, result.sha256, result.size = md5, sha, part.stat().st_size
            result.md5_expected, result.md5_verified = expect_md5, bool(expect_md5)
            os.replace(part, dest)
            result.status, result.fetched_at = "downloaded", utcnow()
            return result
        except Permanent as exc:
            _unlink_quiet(part)
            result.status, result.message = "failed", str(exc)
            return result
        except Retry as exc:
            last = str(exc)
        except urllib.error.HTTPError as exc:
            body = _error_text(exc)
            if exc.code == 416 and part.exists():
                _unlink_quiet(part)
                last = "HTTP 416 while resuming; restarting from scratch"
            elif exc.code in RETRY_CODES:
                last = f"HTTP {exc.code} {exc.reason}: {body}".strip()
                retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
                if retry_after.isdigit():
                    wait = min(int(retry_after), 60)
            else:
                hint = " (login or bot protection?)" if exc.code in (401, 403) else ""
                result.status = "failed"
                result.message = f"HTTP {exc.code} {exc.reason}{hint}: {body}".strip()
                return result
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ssl.SSLCertVerificationError):
                result.status, result.host_error = "failed", True
                result.message = (f"TLS certificate check failed ({exc.reason}). Not retrying: update your "
                                  "CA certificates, or download this file manually.")
                return result
            tunnel = re.search(r"Tunnel connection failed: (\d{3})", str(exc.reason))
            if tunnel and int(tunnel.group(1)) not in RETRY_CODES:
                result.status, result.host_error = "failed", True
                result.message = (f"a proxy between this computer and the host refused the connection "
                                  f"(HTTP {tunnel.group(1)}). Not retrying: that is a policy decision.")
                return result
            last, host_level = f"network error: {exc.reason}", True
        except (socket.timeout, TimeoutError, ConnectionError, http.client.HTTPException,
                ssl.SSLError) as exc:
            last, host_level = f"{type(exc).__name__}: {exc}", True
        if attempt < retries:
            say(f"  retry {attempt}/{retries - 1} in {wait:.0f}s ({last})")
            time.sleep(wait)
    result.status, result.host_error = "failed", host_level
    result.message = f"gave up after {retries} attempts: {last}"
    return result


def fetch_first(urls, dest: Path, tmpl: Result, **kwargs) -> Result:
    """Try candidate URLs lazily, in order, until one works. An existing file needs no URL."""
    if dest.exists():
        return fetch("", dest, tmpl, **kwargs)
    tried, first, host_down = [], "", False
    for url in urls:
        first = first or url
        result = fetch(url, dest, tmpl, **kwargs)
        if result.status != "failed":
            return result
        tried.append(f"{url} -> {result.message}")
        host_down = result.host_error
        if host_down:  # the host itself is unreachable: other links on it cannot work
            break
    failed = replace(tmpl, url=first, status="failed", host_error=host_down)
    failed.message = " | ".join(tried) if tried else "no download link found"
    return failed


def http_get_text(url: str, timeout: int = 60, limit: int = 5_000_000) -> str:
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/json,*/*"})
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return resp.read(limit).decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------------------
# Inspection helpers
# ---------------------------------------------------------------------------------------

def describe_csv(path: Path, tokens: tuple[str, ...] = ()) -> dict:
    """Header, approximate row count and token hits, without loading the file into memory."""
    header: list[str] = []
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(path, "r", encoding=encoding, newline="") as fh:
                header = next(csv.reader(fh), [])
            break
        except UnicodeDecodeError:
            continue
    lines, last = 0, b""
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            lines += chunk.count(b"\n")
            last = chunk[-1:]
    if last and last != b"\n":
        lines += 1
    lowered = [col.lower() for col in header]
    return {
        "columns": len(header),
        "rows": max(lines - 1, 0),
        "tokens": {tok: any(tok in col for col in lowered) for tok in tokens},
    }


def csv_note(info: dict) -> str:
    note = f"{info['columns']} columns, ~{info['rows']:,} rows"
    if info["tokens"]:
        hits = ", ".join(f"{tok}={'yes' if hit else 'NO'}" for tok, hit in info["tokens"].items())
        note += f"; header mentions {hits}"
    return note


def characteristic_counts(path: Path) -> dict[str, int]:
    """Rows per characteristic in a WQP result file (streams the file; empty if no such column)."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(path, "r", encoding=encoding, newline="") as fh:
                reader = csv.reader(fh)
                lowered = [col.lower() for col in next(reader, [])]
                index = next((i for i, c in enumerate(lowered) if "characteristic" in c and "name" in c), None)
                if index is None:
                    index = next((i for i, c in enumerate(lowered) if "characteristic" in c), None)
                if index is None:
                    return {}
                counts: dict[str, int] = {}
                for row in reader:
                    if len(row) > index:
                        counts[row[index]] = counts.get(row[index], 0) + 1
                return counts
        except UnicodeDecodeError:
            continue
    return {}


def summarise_zip(path: Path, limit: int = 8) -> str:
    with zipfile.ZipFile(path) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
    csvs = sorted(n for n in names if n.lower().endswith(".csv"))
    shown = csvs[:limit]
    more = f", +{len(csvs) - limit} more" if len(csvs) > limit else ""
    listing = ", ".join(Path(n).name for n in shown)
    return f"{len(names)} files, {len(csvs)} CSV" + (f": {listing}{more}" if listing else "")


def extract_zip(zip_path: Path, target: Path) -> str:
    """Extract beside the archive. Never overwrites a non-empty target; refuses unsafe paths."""
    if target.exists() and any(target.iterdir()):
        return f"already extracted at {target}"
    with zipfile.ZipFile(zip_path) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        root = target.resolve()
        for info in infos:
            resolved = (root / info.filename).resolve()
            if resolved != root and root not in resolved.parents:
                raise ValueError(f"unsafe path in archive: {info.filename}")
        need = sum(i.file_size for i in infos)
        free = free_bytes(target.parent)
        if free < need + 100 * MB:
            raise OSError(f"not enough disk space to extract: need {fmt_bytes(need)}, "
                          f"{fmt_bytes(free)} free")
        target.mkdir(parents=True, exist_ok=True)
        z.extractall(target)
    return f"extracted {len(infos)} files ({fmt_bytes(need)}) to {target}"


# ---------------------------------------------------------------------------------------
# Source runners
# ---------------------------------------------------------------------------------------

_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_DOWNLOAD_LINK = re.compile(
    r"""href\s*=\s*["']([^"'<>]*?/resource/""" + _UUID + r"""/download/[^"'<>#?]+)""", re.I)


def discover_cwc_links(kind: str, timeout: int) -> dict[str, str]:
    """File name (lower case) -> absolute download URL, read from the portal's dataset page."""
    page_url = CWC_ROOT + CWC_DATASETS[kind][1]
    try:
        page = http_get_text(page_url, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - falls back to the pinned links
        say(f"  note: could not read {page_url} ({exc}); using pinned links")
        return {}
    links: dict[str, str] = {}
    for match in _DOWNLOAD_LINK.finditer(page):
        url = urllib.parse.urljoin(page_url, html_lib.unescape(match.group(1)))
        if not _on_portal_host(url):  # the page is untrusted input: never follow it to another host
            continue
        name = urllib.parse.unquote(url.rsplit("/", 1)[-1]).lower()
        links.setdefault(name, url)
    return links


def _on_portal_host(url: str) -> bool:
    return urllib.parse.urlsplit(url).netloc.lower() == urllib.parse.urlsplit(CWC_ROOT).netloc.lower()


def cwc_candidates(kind: str, period: str, rid: str, portal_name: str,
                   discovered: dict[str, str], timeout: int):
    """Candidate URLs, best first. Lazy, so the API fallback only runs if earlier ones fail."""
    dataset_id = CWC_DATASETS[kind][0]
    seen: set[str] = set()

    def fresh(url: str) -> bool:
        if url in seen:
            return False
        seen.add(url)
        return True

    exact = discovered.get(portal_name.lower())
    if exact and fresh(exact):                       # 1. link exactly as the page lists it
        yield exact
    for name, url in discovered.items():             # 2. same state/period, if the file was renamed
        if kind in name and "_ap_" in name and period in name and fresh(url):
            yield url
    pinned = f"{CWC_ROOT}/dataset/{dataset_id}/resource/{rid}/download/{portal_name}"
    if fresh(pinned):                                # 3. link read from the portal when this was written
        yield pinned
    prefixed = f"{CWC_ROOT}/en/dataset/{dataset_id}/resource/{rid}/download/{portal_name}"
    if fresh(prefixed):                              # 4. same, with the language prefix
        yield prefixed
    try:                                             # 5. ask the portal's API for the resource URL
        payload = json.loads(http_get_text(f"{CWC_ROOT}/api/3/action/resource_show?id={rid}", timeout))
        api_url = urllib.parse.urljoin(CWC_ROOT + "/", payload["result"]["url"])
        if _on_portal_host(api_url) and fresh(api_url):
            yield api_url
    except Exception:  # noqa: BLE001 - optional fallback
        return


def run_cwc(out: Path, args) -> list[Result]:
    results: list[Result] = []
    discovered: dict[str, dict[str, str]] = {}
    for kind, period, rid, portal_name in CWC_FILES:
        dest = out / SUBDIR["cwc"] / f"cwc_{kind}_andhra_{period}.csv"
        tmpl = replace(template("cwc", dest, out), source_name=portal_name)
        if not dest.exists() and kind not in discovered:
            discovered[kind] = discover_cwc_links(kind, args.timeout)
        urls = cwc_candidates(kind, period, rid, portal_name, discovered.get(kind, {}), args.timeout)
        result = fetch_first(urls, dest, tmpl, kind="csv", timeout=args.timeout)
        if result.ok:
            result.note = csv_note(describe_csv(dest, CWC_HEADER_TOKENS[kind]))
        else:
            result.message += f" | download it by hand from {CWC_ROOT}{CWC_DATASETS[kind][1]}"
        results.append(result)
        report(result)
    return results


def wqp_date(value: str) -> str:
    try:
        return datetime.strptime(value, "%Y-%m-%d").strftime("%m-%d-%Y")
    except ValueError:
        raise SystemExit(f"error: date '{value}' must look like 2015-01-01") from None


def wqp_state(value: str) -> str:
    match = re.fullmatch(r"(?:US:)?(\d{1,2})", value.strip().upper())
    if match:
        return f"US:{int(match.group(1)):02d}"
    raise SystemExit("error: --wqp-state must be a FIPS code such as US:10 (Delaware) or 10")


def wqp_urls(state: str, start: str, end: str, characteristics: list[str],
             site_types: list[str], profile: str) -> dict[str, str]:
    def build(endpoint: str, with_profile: bool) -> str:
        params = [("statecode", state)]
        params += [("siteType", s) for s in site_types]
        params += [("characteristicName", c) for c in characteristics]
        params += [("startDateLo", start), ("startDateHi", end), ("mimeType", "csv")]
        if with_profile and profile:
            params.append(("dataProfile", profile))
        query = urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
        return f"{WQP_ROOT}/wqx3/{endpoint}/search?{query}"

    return {"results": build("Result", True), "sites": build("Station", False)}


def run_wqp(out: Path, args) -> list[Result]:
    wanted = args.wqp_characteristic or WQP_CHARACTERISTICS
    urls = wqp_urls(wqp_state(args.wqp_state), wqp_date(args.wqp_start), wqp_date(args.wqp_end),
                    wanted, args.wqp_site_type or WQP_SITE_TYPES, args.wqp_profile)
    results: list[Result] = []
    for key, name in (("results", "wqp_results.csv"), ("sites", "wqp_sites.csv")):
        dest = out / SUBDIR["wqp"] / name
        result = fetch(urls[key], dest, template("wqp", dest, out), kind="csv", resume=False,
                       timeout=max(args.timeout, 600))
        if result.ok:
            info = describe_csv(dest)
            if info["rows"] == 0 and result.status == "downloaded":
                _unlink_quiet(dest)
                result.status = "failed"
                result.message = ("the file has a header but no data rows: the filters matched nothing. "
                                  "Try another --wqp-state, a wider date range or other site types.")
            else:
                result.note = csv_note(info)
                if key == "results":
                    note_characteristics(dest, result, wanted)
        results.append(result)
        report(result)
    return results


def note_characteristics(dest: Path, result: Result, wanted: list[str]) -> None:
    """WQP returns zero rows, not an error, for a characteristic name it does not know."""
    counts = characteristic_counts(dest)
    if not counts:
        return
    result.note += "; rows per characteristic: " + ", ".join(f"{n}={counts.get(n, 0):,}" for n in wanted)
    missing = [n for n in wanted if not counts.get(n)]
    if missing:
        extra = f"no rows for: {', '.join(missing)}. Either this state has none in the period, or the name " \
                "differs from the WQP code list."
        result.message = f"{result.message} {extra}".strip()


def zenodo_url(record: str, name: str) -> str:
    return f"{ZENODO_ROOT}/records/{record}/files/{name}?download=1"


def run_zenodo(out: Path, target: str, args) -> list[Result]:
    results: list[Result] = []
    for record, name, md5, size, kind in ZENODO[target]:
        dest = out / SUBDIR[target] / name
        result = fetch(zenodo_url(record, name), dest, template(target, dest, out), kind=kind,
                       expect_md5="" if args.no_verify else md5, expected_size=size,
                       timeout=args.timeout)
        extra = post_process_zip(out, target, dest, result, args) if result.ok and kind == "zip" else []
        results.append(result)
        report(result)
        for problem in extra:
            results.append(problem)
            report(problem)
        if result.ok and name.startswith("GRQA_data_catalog"):
            say("  next: open this PDF and check whether alkalinity, conductivity and orthophosphate "
                "are among the GRQA parameters")
    return results


def post_process_zip(out: Path, target: str, zip_path: Path, result: Result, args) -> list[Result]:
    """Summarise (and usually unpack) a downloaded archive.

    The archive's own Result stays as it is, because the download itself succeeded. A failed
    unpack comes back as an extra failed Result, so the tracker shows Partial, not Downloaded.
    """
    big_grqa = target == "grqa-data"
    try:
        result.note = summarise_zip(zip_path, limit=60 if big_grqa else 8)
    except zipfile.BadZipFile as exc:
        result.status, result.message = "failed", f"not a valid zip archive: {exc}"
        return []
    should_extract = args.extract_grqa_data if big_grqa else not args.no_extract
    if not should_extract:
        if big_grqa:
            result.note += " | left zipped (use --extract-grqa-data to unpack)"
        return []
    folder = zip_path.with_suffix("")
    try:
        result.note += f" | {extract_zip(zip_path, folder)}"
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        failed = replace(result, local=folder.relative_to(out).as_posix() + "/", status="failed",
                         note="", message=f"extraction failed: {exc}")
        return [failed]
    return []


# ---------------------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------------------

def report(result: Result) -> None:
    tag = {"downloaded": "ok", "present": "kept", "failed": "FAILED"}[result.status]
    line = f"  [{tag}] {result.local}"
    if result.ok:
        line += f"  {fmt_bytes(result.size)}"
        if result.md5_verified:
            line += "  md5 verified"
    say(line)
    if result.note:
        say(f"        {result.note}")
    if result.message:
        say(f"        {result.message}")


def status_word(results: list[Result]) -> str:
    if not results:
        return "Not started"
    good = sum(1 for r in results if r.ok)
    if good == len(results):
        return "Downloaded"
    return "Failed" if good == 0 else "Partial"


def print_tracker(results: list[Result]) -> None:
    say("\nDataset collection tracker\n")
    for name in TRACKER_ORDER:
        say(f"{name}: {status_word([r for r in results if r.dataset == name])}")
    say("Landsat: Not started (feature extraction, not a download; needs the combined samples table)")
    say("TerraClimate: Not started (feature extraction, not a download; needs the combined samples table)")
    say("\nProblems, filenames or download links")
    for r in results:
        if r.ok:
            say(f"- ok      {r.local}  ({fmt_bytes(r.size)})  {r.url}")
        else:
            say(f"- FAILED  {r.local}  {r.url}")
        for detail in (r.note, r.message):  # keep columns, row counts and warnings in the pasted block
            if detail:
                say(f"          {detail}")


def write_manifest(out: Path, results: list[Result]) -> Path:
    path = out / "download_manifest.json"
    entries: dict[str, dict] = {}
    try:
        entries = {e["local"]: e for e in json.loads(path.read_text(encoding="utf-8"))["files"]}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    for r in results:
        if not r.ok:
            continue
        entry = asdict(r)
        entry.pop("host_error", None)
        if r.status == "present":  # keep what the run that actually downloaded it recorded
            earlier = entries.get(r.local, {})
            entry["fetched_at"] = earlier.get("fetched_at", "")
            entry["url"] = r.url or earlier.get("url", "")
        entries[r.local] = entry
    document = {"generated_by": "download_data.py", "updated_at": utcnow(),
                "files": sorted(entries.values(), key=lambda e: e["local"])}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(document, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------

def select_targets(only: list[str] | None, skip: list[str] | None) -> list[str]:
    def expand(names):
        return [t for n in names for t in ALIASES.get(n, [n])]

    chosen = expand(only) if only else list(TARGETS)
    skipped = set(expand(skip or []))
    return [t for t in TARGETS if t in chosen and t not in skipped]


def planned_bytes(targets: list[str]) -> int:
    return sum(size for t in targets if t in ZENODO for _, _, _, size, _ in ZENODO[t])


def dry_run(out: Path, targets: list[str], args) -> int:
    say("DRY RUN: nothing is downloaded or written.\n")
    for target in targets:
        say(f"{DATASET_NAME[target]} [{target}] -> {out / SUBDIR[target]}")
        if target == "cwc":
            for kind, period, rid, name in CWC_FILES:
                say(f"  cwc_{kind}_andhra_{period}.csv  <-  "
                    f"{CWC_ROOT}/dataset/{CWC_DATASETS[kind][0]}/resource/{rid}/download/{name}")
            say("  (at run time the link is re-read from the portal page; the link above is the fallback)")
        elif target == "wqp":
            urls = wqp_urls(wqp_state(args.wqp_state), wqp_date(args.wqp_start), wqp_date(args.wqp_end),
                            args.wqp_characteristic or WQP_CHARACTERISTICS,
                            args.wqp_site_type or WQP_SITE_TYPES, args.wqp_profile)
            say(f"  wqp_results.csv  <-  {urls['results']}")
            say(f"  wqp_sites.csv    <-  {urls['sites']}")
        else:
            for record, name, md5, size, _ in ZENODO[target]:
                say(f"  {name}  ({fmt_bytes(size)}, md5 {md5})  <-  {zenodo_url(record, name)}")
    say(f"\nPlanned download from Zenodo: about {fmt_bytes(planned_bytes(targets))} "
        f"(free space here: {fmt_bytes(free_bytes(out))})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    choices = TARGETS + list(ALIASES)
    parts = __doc__.split("\n\n")
    p = argparse.ArgumentParser(description=parts[0], epilog="\n\n".join(parts[1:]),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/raw", help="output folder (default: data/raw)")
    p.add_argument("--only", nargs="+", choices=choices, help="download only these sources")
    p.add_argument("--skip", nargs="+", choices=choices, default=[], help="skip these sources")
    p.add_argument("--wqp-state", default="US:10", help="FIPS code, e.g. US:10 = Delaware (default)")
    p.add_argument("--wqp-start", default="2015-01-01", help="first sample date, YYYY-MM-DD")
    p.add_argument("--wqp-end", default="2025-12-31", help="last sample date, YYYY-MM-DD")
    p.add_argument("--wqp-site-type", action="append", metavar="NAME",
                   help=f"repeatable; default {WQP_SITE_TYPES}")
    p.add_argument("--wqp-characteristic", action="append", metavar="NAME",
                   help=f"repeatable; default {WQP_CHARACTERISTICS}")
    p.add_argument("--wqp-profile", default="fullPhysChem", help="WQP result data profile")
    p.add_argument("--no-extract", action="store_true", help="do not unzip GEMStat / GRQA metadata")
    p.add_argument("--extract-grqa-data", action="store_true", help="also unzip the 1.2 GB GRQA archive")
    p.add_argument("--no-verify", action="store_true", help="do not compare MD5s (hashes are still recorded)")
    p.add_argument("--timeout", type=int, default=300, help="seconds per network operation")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    targets = select_targets(args.only, args.skip)
    if not targets:
        say("Nothing selected.")
        return 2
    if args.dry_run:
        return dry_run(out, targets, args)

    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        say(f"Cannot create the output folder {out}: {exc}")
        return 2
    say(f"Output folder: {out.resolve()}")
    say(f"Zenodo downloads planned: about {fmt_bytes(planned_bytes(targets))}; "
        f"free space: {fmt_bytes(free_bytes(out))}")
    results: list[Result] = []
    for target in targets:
        say(f"\n== {DATASET_NAME[target]} [{target}] ==")
        if target == "cwc":
            results += run_cwc(out, args)
        elif target == "wqp":
            results += run_wqp(out, args)
        else:
            results += run_zenodo(out, target, args)

    manifest = write_manifest(out, results)
    print_tracker(results)
    say(f"\nManifest: {manifest}")
    say("Raw files are git-ignored. Check each source's licence before publishing any of them.")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
