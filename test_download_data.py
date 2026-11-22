"""Tests for download_data.py. Everything runs against a local mock server: no real host is contacted."""
import csv
import hashlib
import http.server
import io
import json
import sys
import threading
import urllib.error
import urllib.parse
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent, HERE.parent / "src"):
    if (candidate / "download_data.py").exists():
        sys.path.insert(0, str(candidate))
        break
import download_data as dd  # noqa: E402


# ---------------------------------------------------------------- mock server

def body_route(body: bytes, ctype: str = "application/octet-stream", honor_range: bool = True):
    def route(h, n):
        rng = h.headers.get("Range")
        if rng and honor_range:
            start = int(rng.split("=")[1].rstrip("-"))
            chunk = body[start:]
            h.send_response(206)
            h.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        else:
            chunk = body
            h.send_response(200)
        h.send_header("Content-Type", ctype)
        h.send_header("Content-Length", str(len(chunk)))
        h.end_headers()
        h.wfile.write(chunk)
    return route


def status_route(code: int, body: bytes = b"", ctype: str = "text/plain"):
    def route(h, n):
        h.send_response(code)
        h.send_header("Content-Type", ctype)
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)
    return route


def flaky_route(fail_times: int, code: int, then):
    def route(h, n):
        if n <= fail_times:
            status_route(code, b"busy")(h, n)
        else:
            then(h, n)
    return route


def truncated_then_ok(body: bytes, send: int):
    def route(h, n):
        if n == 1:
            h.send_response(200)
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            h.wfile.write(body[:send])
            h.wfile.flush()
            h.close_connection = True
        else:
            body_route(body)(h, n)
    return route


class MockServer:
    def __init__(self):
        self.routes, self.requests, self.counts = {}, [], {}
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                path = urllib.parse.urlsplit(self.path).path
                outer.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
                outer.counts[path] = outer.counts.get(path, 0) + 1
                route = outer.routes.get(path) or status_route(404, b"not found")
                route(self, outer.counts[path])

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    for key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(dd, "BACKOFF_SECONDS", 0)


@pytest.fixture
def server():
    srv = MockServer()
    srv.start()
    yield srv
    srv.stop()


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def make_zip(members: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


def args_for(*argv):
    ns = dd.build_parser().parse_args(list(argv))
    ns.timeout = 10
    return ns


def tmpl(out: Path, name: str, source: str = "cwc"):
    return dd.template(source, out / "sub" / name, out)


# ---------------------------------------------------------------- fetch engine

def test_fetch_downloads_and_verifies_md5(server, tmp_path):
    body = b"a,b\n1,2\n" * 100
    server.routes["/f.csv"] = body_route(body, "text/csv")
    dest = tmp_path / "sub" / "f.csv"
    r = dd.fetch(server.url + "/f.csv", dest, tmpl(tmp_path, "f.csv"), expect_md5=md5(body))
    assert r.status == "downloaded" and r.md5_verified and r.ok
    assert dest.read_bytes() == body
    assert not dest.with_name("f.csv.part").exists()
    assert r.size == len(body) and r.sha256 == hashlib.sha256(body).hexdigest()
    assert r.fetched_at.endswith("Z")


def test_fetch_never_overwrites_an_existing_file(server, tmp_path):
    server.routes["/f.csv"] = body_route(b"new,data\n1,2\n", "text/csv")
    dest = tmp_path / "sub" / "f.csv"
    dest.parent.mkdir()
    dest.write_bytes(b"old")
    r = dd.fetch(server.url + "/f.csv", dest, tmpl(tmp_path, "f.csv"))
    assert r.status == "present" and r.ok
    assert dest.read_bytes() == b"old"
    assert server.requests == []


def test_existing_file_with_wrong_md5_is_kept_and_warned(tmp_path):
    dest = tmp_path / "sub" / "f.zip"
    dest.parent.mkdir()
    dest.write_bytes(b"PKjunk")
    r = dd.fetch("http://unused.invalid/f.zip", dest, tmpl(tmp_path, "f.zip"), kind="zip", expect_md5="0" * 32)
    assert r.status == "present" and not r.md5_verified
    assert "WARNING" in r.message and dest.read_bytes() == b"PKjunk"


def test_md5_mismatch_fails_retries_and_leaves_nothing(server, tmp_path):
    server.routes["/f.csv"] = body_route(b"a,b\n1,2\n", "text/csv")
    dest = tmp_path / "sub" / "f.csv"
    r = dd.fetch(server.url + "/f.csv", dest, tmpl(tmp_path, "f.csv"), expect_md5="0" * 32, retries=2)
    assert r.status == "failed" and "does not match" in r.message
    assert not dest.exists() and not dest.with_name("f.csv.part").exists()
    assert len(server.requests) == 2


def test_html_page_served_as_200_is_rejected_for_csv(server, tmp_path):
    server.routes["/login"] = body_route(b"<!DOCTYPE html><html><body>Please log in</body></html>", "text/html")
    dest = tmp_path / "sub" / "f.csv"
    r = dd.fetch(server.url + "/login", dest, tmpl(tmp_path, "f.csv"), kind="csv")
    assert r.status == "failed" and "web page" in r.message
    assert not dest.exists() and not dest.with_name("f.csv.part").exists()
    assert len(server.requests) == 1  # permanent: not retried


def test_zip_must_start_with_pk(server, tmp_path):
    server.routes["/a.zip"] = body_route(b"<html>nope</html>", "text/html")
    r = dd.fetch(server.url + "/a.zip", tmp_path / "sub" / "a.zip", tmpl(tmp_path, "a.zip"), kind="zip")
    assert r.status == "failed" and "expected a zip" in r.message


def test_resumes_a_partial_download(server, tmp_path):
    body = bytes(range(256)) * 40
    server.routes["/big.bin"] = body_route(body)
    dest = tmp_path / "sub" / "big.bin"
    dest.parent.mkdir()
    dest.with_name("big.bin.part").write_bytes(body[:1000])
    r = dd.fetch(server.url + "/big.bin", dest, tmpl(tmp_path, "big.bin"), kind="any", expect_md5=md5(body))
    assert r.status == "downloaded" and dest.read_bytes() == body
    assert server.requests[0][1]["range"] == "bytes=1000-"


def test_restarts_when_the_server_ignores_range(server, tmp_path):
    body = bytes(range(256)) * 40
    server.routes["/big.bin"] = body_route(body, honor_range=False)
    dest = tmp_path / "sub" / "big.bin"
    dest.parent.mkdir()
    dest.with_name("big.bin.part").write_bytes(b"junk" * 100)
    r = dd.fetch(server.url + "/big.bin", dest, tmpl(tmp_path, "big.bin"), kind="any", expect_md5=md5(body))
    assert r.status == "downloaded" and dest.read_bytes() == body


def test_resume_disabled_discards_a_stale_part_file(server, tmp_path):
    body = b"a,b\n1,2\n"
    server.routes["/q.csv"] = body_route(body, "text/csv")
    dest = tmp_path / "sub" / "q.csv"
    dest.parent.mkdir()
    dest.with_name("q.csv.part").write_bytes(b"stale")
    r = dd.fetch(server.url + "/q.csv", dest, tmpl(tmp_path, "q.csv"), resume=False)
    assert r.status == "downloaded" and dest.read_bytes() == body
    assert "range" not in server.requests[0][1]


def test_404_is_not_retried_and_403_hints_at_login(server, tmp_path):
    server.routes["/denied"] = status_route(403, b"Forbidden")
    r404 = dd.fetch(server.url + "/missing", tmp_path / "sub" / "a.csv", tmpl(tmp_path, "a.csv"))
    r403 = dd.fetch(server.url + "/denied", tmp_path / "sub" / "b.csv", tmpl(tmp_path, "b.csv"))
    assert r404.status == "failed" and r404.message.startswith("HTTP 404")
    assert r403.status == "failed" and "login or bot protection" in r403.message
    assert [p for p, _ in server.requests] == ["/missing", "/denied"]


def test_retries_5xx_then_succeeds(server, tmp_path):
    body = b"a,b\n1,2\n"
    server.routes["/f.csv"] = flaky_route(2, 503, body_route(body, "text/csv"))
    r = dd.fetch(server.url + "/f.csv", tmp_path / "sub" / "f.csv", tmpl(tmp_path, "f.csv"), retries=3)
    assert r.status == "downloaded" and len(server.requests) == 3


def test_gives_up_after_the_retry_limit(server, tmp_path):
    server.routes["/f.csv"] = status_route(503, b"busy")
    r = dd.fetch(server.url + "/f.csv", tmp_path / "sub" / "f.csv", tmpl(tmp_path, "f.csv"), retries=3)
    assert r.status == "failed" and "gave up after 3 attempts" in r.message
    assert len(server.requests) == 3


def test_truncated_body_is_detected_and_resumed(server, tmp_path):
    body = bytes(range(256)) * 20
    server.routes["/t.bin"] = truncated_then_ok(body, 700)
    dest = tmp_path / "sub" / "t.bin"
    r = dd.fetch(server.url + "/t.bin", dest, tmpl(tmp_path, "t.bin"), kind="any", expect_md5=md5(body))
    assert r.status == "downloaded" and dest.read_bytes() == body
    assert server.requests[1][1]["range"] == "bytes=700-"


def test_empty_204_response_is_a_clear_failure(server, tmp_path):
    server.routes["/none"] = status_route(204)
    r = dd.fetch(server.url + "/none", tmp_path / "sub" / "n.csv", tmpl(tmp_path, "n.csv"))
    assert r.status == "failed" and "no records" in r.message


def test_proxy_policy_refusal_is_not_retried(tmp_path, monkeypatch):
    calls = []

    def refuse(request, timeout=None):
        calls.append(request.full_url)
        raise urllib.error.URLError(OSError("Tunnel connection failed: 403 Forbidden"))

    monkeypatch.setattr(dd.urllib.request, "urlopen", refuse)
    r = dd.fetch("https://blocked.example/a.csv", tmp_path / "sub" / "a.csv", tmpl(tmp_path, "a.csv"), retries=3)
    assert r.status == "failed" and r.host_error and "proxy" in r.message
    assert len(calls) == 1


def test_unreachable_host_is_retried_then_other_links_on_it_are_skipped(tmp_path):
    import socket
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()  # nothing listens here any more: connection refused
    urls = [f"http://127.0.0.1:{port}/one.csv", f"http://127.0.0.1:{port}/two.csv"]
    dest = tmp_path / "sub" / "a.csv"
    r = dd.fetch_first(iter(urls), dest, tmpl(tmp_path, "a.csv"), retries=2)
    assert r.status == "failed" and r.host_error and "gave up after 2 attempts" in r.message
    assert "two.csv" not in r.message  # the second link was never tried


def test_http_errors_do_not_mark_the_host_as_down(server, tmp_path):
    first = dd.fetch(server.url + "/missing", tmp_path / "sub" / "a.csv", tmpl(tmp_path, "a.csv"))
    server.routes["/busy"] = status_route(503, b"busy")
    second = dd.fetch(server.url + "/busy", tmp_path / "sub" / "b.csv", tmpl(tmp_path, "b.csv"), retries=2)
    assert not first.host_error and not second.host_error


def test_disk_space_guard_stops_before_any_request(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "free_bytes", lambda path: 1)
    server.routes["/big.zip"] = body_route(make_zip({"a": b"x"}))
    r = dd.fetch(server.url + "/big.zip", tmp_path / "sub" / "big.zip", tmpl(tmp_path, "big.zip"),
                 kind="zip", expected_size=10 * dd.MB)
    assert r.status == "failed" and "not enough disk space" in r.message
    assert server.requests == []


# ---------------------------------------------------------------- India CWC

CHEM_CSV = b"Station,Date,Total Alkalinity,Total Phosphorus\nS1,2020-01-01,100,0.1\nS2,2020-02-01,110,0.2\n"
PHYS_CSV = b"Station,Date,Electrical Conductivity\nS1,2020-01-01,450\nS2,2020-02-01,470\n"
PHYS_NO_EC = b"Station,Date,Temperature\nS1,2020-01-01,25\n"


def csv_for(kind: str) -> bytes:
    return CHEM_CSV if kind == "chemical" else PHYS_CSV


def pinned_path(kind: str, rid: str, name: str) -> str:
    return f"/dataset/{dd.CWC_DATASETS[kind][0]}/resource/{rid}/download/{name}"


def test_cwc_uses_links_from_the_portal_page_even_if_ids_changed(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "CWC_ROOT", server.url)
    fake = {}
    for i, (kind, period, rid, name) in enumerate(dd.CWC_FILES):
        fake_rid = f"0000000{i}-1111-2222-3333-444444444444"
        fake[(kind, name)] = fake_rid
        server.routes[pinned_path(kind, fake_rid, name)] = body_route(csv_for(kind), "text/csv")
    for kind in ("chemical", "physical"):
        anchors = "".join(
            f'<a href="{pinned_path(k, fake[(k, name)], name)}">Download</a>\n'
            for k, _, _, name in dd.CWC_FILES if k == kind)
        server.routes[dd.CWC_DATASETS[kind][1]] = body_route(f"<html>{anchors}</html>".encode(), "text/html")
    out = tmp_path / "raw"
    results = dd.run_cwc(out, args_for())
    assert [r.status for r in results] == ["downloaded"] * 4
    assert (out / "india_cwc" / "cwc_chemical_andhra_1961_2020.csv").read_bytes() == CHEM_CSV
    assert (out / "india_cwc" / "cwc_physical_andhra_2021_2025.csv").read_bytes() == PHYS_CSV
    for kind, _, rid, name in dd.CWC_FILES:  # the pinned (stale) links were never needed
        assert server.counts.get(pinned_path(kind, rid, name), 0) == 0
    assert "alkalinity=yes" in results[0].note and "conduct=yes" in results[2].note


def test_cwc_ignores_page_links_that_point_to_another_host(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "CWC_ROOT", server.url)
    kind, period, rid, name = dd.CWC_FILES[0]
    evil = f"http://evil.invalid/dataset/{dd.CWC_DATASETS[kind][0]}/resource/{rid}/download/{name}"
    server.routes[dd.CWC_DATASETS[kind][1]] = body_route(f'<a href="{evil}">Download</a>'.encode(), "text/html")
    assert dd.discover_cwc_links(kind, 5) == {}
    api = json.dumps({"success": True, "result": {"url": "http://evil.invalid/x.csv"}}).encode()
    server.routes["/api/3/action/resource_show"] = body_route(api, "application/json")
    urls = list(dd.cwc_candidates(kind, period, rid, name, {}, 5))
    assert urls and all(u.startswith(server.url) for u in urls)


def test_cwc_falls_back_to_pinned_links_when_the_page_is_unreachable(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "CWC_ROOT", server.url)
    for kind, _, rid, name in dd.CWC_FILES:
        server.routes[pinned_path(kind, rid, name)] = body_route(csv_for(kind), "text/csv")
    results = dd.run_cwc(tmp_path / "raw", args_for())
    assert [r.status for r in results] == ["downloaded"] * 4
    assert all(r.url.startswith(server.url + "/dataset/") for r in results)


def test_cwc_falls_back_to_the_ckan_api(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "CWC_ROOT", server.url)
    by_rid = {rid: name for _, _, rid, name in dd.CWC_FILES}
    kind_of = {name: kind for kind, _, _, name in dd.CWC_FILES}

    def api(h, n):
        rid = urllib.parse.parse_qs(urllib.parse.urlsplit(h.path).query)["id"][0]
        payload = json.dumps({"success": True, "result": {"url": f"{server.url}/files/{by_rid[rid]}"}})
        body_route(payload.encode(), "application/json")(h, n)

    server.routes["/api/3/action/resource_show"] = api
    for name, kind in kind_of.items():
        server.routes[f"/files/{name}"] = body_route(csv_for(kind), "text/csv")
    results = dd.run_cwc(tmp_path / "raw", args_for())
    assert [r.status for r in results] == ["downloaded"] * 4


def test_cwc_login_page_is_reported_with_a_manual_link(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "CWC_ROOT", server.url)
    login = body_route(b"<html><body>Sign in to continue</body></html>", "text/html")
    for kind, _, rid, name in dd.CWC_FILES:
        server.routes[pinned_path(kind, rid, name)] = login
        server.routes["/en" + pinned_path(kind, rid, name)] = login
    out = tmp_path / "raw"
    results = dd.run_cwc(out, args_for())
    assert all(r.status == "failed" for r in results)
    assert "web page" in results[0].message and "download it by hand" in results[0].message
    assert dd.status_word(results) == "Failed"
    assert not list((out / "india_cwc").glob("*.csv"))


def test_cwc_flags_a_physical_file_without_a_conductivity_column(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "CWC_ROOT", server.url)
    for kind, _, rid, name in dd.CWC_FILES:
        data = PHYS_NO_EC if kind == "physical" else CHEM_CSV
        server.routes[pinned_path(kind, rid, name)] = body_route(data, "text/csv")
    results = dd.run_cwc(tmp_path / "raw", args_for())
    assert "conduct=NO" in results[2].note


def test_cwc_files_already_present_cause_no_requests(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "CWC_ROOT", server.url)
    out = tmp_path / "raw"
    (out / "india_cwc").mkdir(parents=True)
    for kind, period, _, _ in dd.CWC_FILES:
        (out / "india_cwc" / f"cwc_{kind}_andhra_{period}.csv").write_bytes(csv_for(kind))
    results = dd.run_cwc(out, args_for())
    assert [r.status for r in results] == ["present"] * 4
    assert server.requests == []


# ---------------------------------------------------------------- Water Quality Portal

def test_wqp_urls_follow_the_documented_format():
    urls = dd.wqp_urls("US:10", "01-01-2015", "12-31-2025", dd.WQP_CHARACTERISTICS,
                       dd.WQP_SITE_TYPES, "fullPhysChem")
    res = urllib.parse.urlsplit(urls["results"])
    assert res.path == "/wqx3/Result/search"
    q = urllib.parse.parse_qs(res.query)
    assert q["statecode"] == ["US:10"] and "statecode=US%3A10" in urls["results"]
    assert q["characteristicName"] == dd.WQP_CHARACTERISTICS
    assert q["siteType"] == dd.WQP_SITE_TYPES
    assert q["startDateLo"] == ["01-01-2015"] and q["startDateHi"] == ["12-31-2025"]
    assert q["mimeType"] == ["csv"] and q["dataProfile"] == ["fullPhysChem"]
    sites = urllib.parse.urlsplit(urls["sites"])
    assert sites.path == "/wqx3/Station/search"
    assert "dataProfile" not in urllib.parse.parse_qs(sites.query)


def test_wqp_input_validation():
    assert dd.wqp_date("2015-01-31") == "01-31-2015"
    assert dd.wqp_state("10") == "US:10"
    assert dd.wqp_state("US:10") == "US:10"
    assert dd.wqp_state("us:5") == "US:05"
    assert dd.wqp_state("5") == "US:05"
    with pytest.raises(SystemExit):
        dd.wqp_date("31/01/2015")
    for bad in ("DE", "123", "US:", ""):
        with pytest.raises(SystemExit):
            dd.wqp_state(bad)


def test_wqp_header_only_result_is_a_failure_and_leaves_no_file(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "WQP_ROOT", server.url)
    server.routes["/wqx3/Result/search"] = body_route(b"Org,Date,Value\n", "text/csv")
    server.routes["/wqx3/Station/search"] = body_route(b"Site,Lat,Lon\nA,39.1,-75.5\n", "text/csv")
    out = tmp_path / "raw"
    results = dd.run_wqp(out, args_for())
    assert results[0].status == "failed" and "no data rows" in results[0].message
    assert results[1].status == "downloaded" and "~1 rows" in results[1].note
    assert not (out / "usa_wqp" / "wqp_results.csv").exists()
    assert dd.status_word(results) == "Partial"


def test_wqp_reports_rows_per_requested_characteristic(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "WQP_ROOT", server.url)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["OrganizationIdentifier", "CharacteristicName", "ResultMeasureValue"])
    for name, times in (("Alkalinity, total", 2), ("Specific conductance", 3), ("Phosphorus", 1)):
        for i in range(times):
            writer.writerow(["ORG", name, i])
    server.routes["/wqx3/Result/search"] = body_route(buf.getvalue().encode(), "text/csv")
    server.routes["/wqx3/Station/search"] = body_route(b"Site,Lat,Lon\nA,39.1,-75.5\n", "text/csv")
    results = dd.run_wqp(tmp_path / "raw", args_for())
    note = results[0].note
    assert "Alkalinity, total=2" in note and "Specific conductance=3" in note
    assert "Orthophosphate=0" in note and "Phosphorus=1" in note
    assert "no rows for: Orthophosphate" in results[0].message
    assert results[0].status == "downloaded" and results[1].message == ""


def test_tracker_block_repeats_notes_and_warnings_of_successful_files(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dd, "WQP_ROOT", server.url)
    server.routes["/wqx3/Result/search"] = body_route(
        b"CharacteristicName,Value\nPhosphorus,1\n", "text/csv")
    server.routes["/wqx3/Station/search"] = body_route(b"Site,Lat,Lon\nA,39.1,-75.5\n", "text/csv")
    assert dd.main(["--out", str(tmp_path / "raw"), "--only", "wqp"]) == 0
    text = capsys.readouterr().out
    block = text.split("Problems, filenames or download links", 1)[1]
    assert "USA Water Quality Portal: Downloaded" in text
    assert "no rows for: Alkalinity, total, Specific conductance, Orthophosphate" in block
    assert "rows per characteristic:" in block and "3 columns, ~1 rows" in block


def test_wqp_command_line_options_reach_the_request_and_the_row_counts(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "WQP_ROOT", server.url)
    server.routes["/wqx3/Result/search"] = body_route(
        b"CharacteristicName,Value\nNitrate,1\nNitrate,2\n", "text/csv")
    server.routes["/wqx3/Station/search"] = body_route(b"Site,Lat,Lon\nA,44.0,-72.7\n", "text/csv")
    args = args_for("--wqp-state", "50", "--wqp-start", "2020-02-03", "--wqp-end", "2021-04-05",
                    "--wqp-characteristic", "Nitrate", "--wqp-characteristic", "Turbidity",
                    "--wqp-site-type", "Lake, Reservoir, Impoundment", "--wqp-profile", "narrow")
    results = dd.run_wqp(tmp_path / "raw", args)
    sent = urllib.parse.parse_qs(urllib.parse.urlsplit(server.requests[0][0]).query)
    assert sent["statecode"] == ["US:50"]
    assert sent["characteristicName"] == ["Nitrate", "Turbidity"]
    assert sent["siteType"] == ["Lake, Reservoir, Impoundment"]
    assert sent["startDateLo"] == ["02-03-2020"] and sent["startDateHi"] == ["04-05-2021"]
    assert sent["dataProfile"] == ["narrow"]
    assert "Nitrate=2" in results[0].note and "Turbidity=0" in results[0].note
    assert "Alkalinity" not in results[0].note


def test_characteristic_counts_handles_other_column_names_and_missing_columns(tmp_path):
    wqx3 = tmp_path / "wqx3.csv"
    wqx3.write_bytes(b"Result_Characteristic,Value\nOrthophosphate,1\nOrthophosphate,2\n")
    assert dd.characteristic_counts(wqx3) == {"Orthophosphate": 2}
    other = tmp_path / "other.csv"
    other.write_bytes(b"a,b\n1,2\n")
    assert dd.characteristic_counts(other) == {}


def test_wqp_downloads_both_files(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "WQP_ROOT", server.url)
    server.routes["/wqx3/Result/search"] = body_route(b"Org,Date,Value\nX,2020-01-01,5\n", "text/csv")
    server.routes["/wqx3/Station/search"] = body_route(b"Site,Lat,Lon\nA,39.1,-75.5\n", "text/csv")
    results = dd.run_wqp(tmp_path / "raw", args_for("--wqp-state", "10"))
    assert [r.status for r in results] == ["downloaded", "downloaded"]
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(server.requests[0][0]).query))
    assert query["statecode"] == "US:10"


# ---------------------------------------------------------------- archives and inspection

def test_extract_zip_refuses_path_traversal(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        dd.extract_zip(z, tmp_path / "evil")
    assert not (tmp_path / "evil.txt").exists()


def test_extract_zip_extracts_once_and_never_overwrites(tmp_path):
    z = tmp_path / "a.zip"
    z.write_bytes(make_zip({"x/one.csv": b"a\n1\n", "two.csv": b"b\n2\n"}))
    target = tmp_path / "a"
    assert dd.extract_zip(z, target).startswith("extracted 2 files")
    (target / "two.csv").write_bytes(b"edited")
    assert dd.extract_zip(z, target).startswith("already extracted")
    assert (target / "two.csv").read_bytes() == b"edited"


def test_summarise_zip_lists_csv_members(tmp_path):
    z = tmp_path / "a.zip"
    z.write_bytes(make_zip({f"p{i}_GRQA.csv": b"a\n" for i in range(12)} | {"README.txt": b"hi"}))
    text = dd.summarise_zip(z, limit=3)
    assert text.startswith("13 files, 12 CSV") and "+9 more" in text
    assert "p0_GRQA.csv" in dd.summarise_zip(z, limit=60)


def test_describe_csv_counts_rows_without_a_trailing_newline(tmp_path):
    f = tmp_path / "x.csv"
    f.write_bytes(b"Station,Total Alkalinity\n1,2\n3,4")
    info = dd.describe_csv(f, ("alkalinity", "conduct"))
    assert info["columns"] == 2 and info["rows"] == 2
    assert info["tokens"] == {"alkalinity": True, "conduct": False}


# ---------------------------------------------------------------- Zenodo targets, end to end

def patch_zenodo(monkeypatch, server, zips_ok=True):
    zip_a = make_zip({"alpha_GFQA.csv": b"a\n1\n", "GEMStat_station_metadata.csv": b"s\n1\n"})
    zip_meta = make_zip({"GRQA_param_stats.csv": b"p\n1\n"})
    zip_data = make_zip({"TP_GRQA.csv": b"v\n1\n", "NO3N_GRQA.csv": b"v\n2\n"})
    readme, pdf = b"# GRQA readme\n", b"%PDF-1.4 fake"
    registry = {
        "gemstat": [("1", "GFQA_v3.zip", md5(zip_a), len(zip_a), "zip")],
        "grqa-info": [("2", "README_v1.4.md", md5(readme), len(readme), "text"),
                      ("2", "GRQA_data_catalog_v1.4.pdf", md5(pdf), len(pdf), "pdf"),
                      ("2", "GRQA_meta_v1.4.zip", md5(zip_meta), len(zip_meta), "zip")],
        "grqa-data": [("2", "GRQA_data_v1.4.zip", md5(zip_data), len(zip_data), "zip")],
    }
    monkeypatch.setattr(dd, "ZENODO", registry)
    monkeypatch.setattr(dd, "ZENODO_ROOT", server.url)
    for entries, blobs in ((registry["gemstat"], [zip_a]),
                           (registry["grqa-info"], [readme, pdf, zip_meta]),
                           (registry["grqa-data"], [zip_data])):
        for (rec, name, _, _, _), blob in zip(entries, blobs):
            server.routes[f"/records/{rec}/files/{name}"] = body_route(blob)
    return registry


def test_end_to_end_zenodo_targets(server, tmp_path, monkeypatch, capsys):
    patch_zenodo(monkeypatch, server)
    out = tmp_path / "raw"
    code = dd.main(["--out", str(out), "--only", "gemstat", "grqa"])
    text = capsys.readouterr().out
    assert code == 0
    assert (out / "gemstat" / "GFQA_v3" / "alpha_GFQA.csv").exists()
    assert (out / "grqa" / "GRQA_meta_v1.4" / "GRQA_param_stats.csv").exists()
    assert (out / "grqa" / "GRQA_data_v1.4.zip").exists()
    assert not (out / "grqa" / "GRQA_data_v1.4").exists()  # big archive stays zipped by default
    assert "TP_GRQA.csv" in text and "left zipped" in text
    assert "GEMStat: Downloaded" in text and "GRQA: Downloaded" in text
    assert "India CWC: Not started" in text and "Landsat: Not started" in text
    manifest = json.loads((out / "download_manifest.json").read_text())
    entry = next(e for e in manifest["files"] if e["local"] == "gemstat/GFQA_v3.zip")
    assert entry["md5_verified"] is True and entry["licence"].startswith("CC BY 4.0")
    assert entry["url"].endswith("/records/1/files/GFQA_v3.zip?download=1")


def test_second_run_keeps_everything_and_makes_no_requests(server, tmp_path, monkeypatch):
    patch_zenodo(monkeypatch, server)
    out = tmp_path / "raw"
    assert dd.main(["--out", str(out), "--only", "gemstat"]) == 0
    first = len(server.requests)
    assert dd.main(["--out", str(out), "--only", "gemstat"]) == 0
    assert len(server.requests) == first
    manifest = json.loads((out / "download_manifest.json").read_text())
    entry = manifest["files"][0]
    assert entry["fetched_at"].endswith("Z") and entry["url"].startswith(server.url)


def test_extract_grqa_data_flag_unpacks_the_big_archive(server, tmp_path, monkeypatch):
    patch_zenodo(monkeypatch, server)
    out = tmp_path / "raw"
    assert dd.main(["--out", str(out), "--only", "grqa-data", "--extract-grqa-data"]) == 0
    assert (out / "grqa" / "GRQA_data_v1.4" / "TP_GRQA.csv").exists()


def test_failed_extraction_makes_the_dataset_partial(server, tmp_path, monkeypatch, capsys):
    bad = make_zip({"../escape.txt": b"x"})
    monkeypatch.setattr(dd, "ZENODO", {"gemstat": [("1", "GFQA_v3.zip", md5(bad), len(bad), "zip")]})
    monkeypatch.setattr(dd, "ZENODO_ROOT", server.url)
    server.routes["/records/1/files/GFQA_v3.zip"] = body_route(bad)
    out = tmp_path / "raw"
    code = dd.main(["--out", str(out), "--only", "gemstat"])
    text = capsys.readouterr().out
    assert code == 1 and "GEMStat: Partial" in text and "unsafe path" in text
    assert (out / "gemstat" / "GFQA_v3.zip").exists()
    assert not (tmp_path / "escape.txt").exists() and not (out / "escape.txt").exists()


def test_checksum_mismatch_fails_unless_no_verify(server, tmp_path, monkeypatch, capsys):
    blob = make_zip({"a.csv": b"x\n1\n"})
    monkeypatch.setattr(dd, "ZENODO", {"gemstat": [("1", "GFQA_v3.zip", "0" * 32, len(blob), "zip")]})
    monkeypatch.setattr(dd, "ZENODO_ROOT", server.url)
    server.routes["/records/1/files/GFQA_v3.zip"] = body_route(blob)
    assert dd.main(["--out", str(tmp_path / "a"), "--only", "gemstat", "--no-extract"]) == 1
    assert "GEMStat: Failed" in capsys.readouterr().out
    assert dd.main(["--out", str(tmp_path / "b"), "--only", "gemstat", "--no-extract", "--no-verify"]) == 0


# ---------------------------------------------------------------- CLI, reporting, manifest

def test_dry_run_writes_nothing_and_makes_no_requests(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dd, "CWC_ROOT", server.url)
    monkeypatch.setattr(dd, "WQP_ROOT", server.url)
    monkeypatch.setattr(dd, "ZENODO_ROOT", server.url)
    out = tmp_path / "raw"
    assert dd.main(["--dry-run", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert not out.exists() and server.requests == []
    for needle in ("cwc_chemical_andhra_1961_2020.csv", "GFQA_v3.zip", "GRQA_meta_v1.4.zip",
                   "/wqx3/Result/search", "statecode=US%3A10", "Planned download from Zenodo"):
        assert needle in text


def test_real_registry_is_internally_consistent():
    assert len(dd.CWC_FILES) == 4
    assert len({rid for _, _, rid, _ in dd.CWC_FILES}) == 4
    uuid = dd._UUID
    import re
    for kind, (ds, page) in dd.CWC_DATASETS.items():
        assert re.fullmatch(uuid, ds) and page.startswith("/en/dataset/")
    for _, _, rid, name in dd.CWC_FILES:
        assert re.fullmatch(uuid, rid) and name.endswith(".csv") and "_ap_" in name
    for target, entries in dd.ZENODO.items():
        for record, name, digest, size, kind in entries:
            assert re.fullmatch(r"[0-9a-f]{32}", digest), (target, name)
            assert kind in ("zip", "pdf", "text") and size > 0 and record.isdigit()
    assert {e[0] for e in dd.ZENODO["gemstat"]} == {"18459694"}
    assert {e[0] for e in dd.ZENODO["grqa-info"] + dd.ZENODO["grqa-data"]} == {"15335450"}


def test_output_survives_a_console_that_cannot_show_non_ascii_text(monkeypatch):
    buffer = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(buffer, encoding="ascii"))
    dd.say("error page said: café हिन्दी")
    sys.stdout.flush()
    assert buffer.getvalue().startswith(b"error page said: caf?")


def test_end_to_end_all_five_targets(server, tmp_path, monkeypatch, capsys):
    patch_zenodo(monkeypatch, server)
    monkeypatch.setattr(dd, "CWC_ROOT", server.url)
    monkeypatch.setattr(dd, "WQP_ROOT", server.url)
    for kind, _, rid, name in dd.CWC_FILES:
        server.routes[pinned_path(kind, rid, name)] = body_route(csv_for(kind), "text/csv")
    server.routes["/wqx3/Result/search"] = body_route(b"Org,Date,Value\nX,2020-01-01,5\n", "text/csv")
    server.routes["/wqx3/Station/search"] = body_route(b"Site,Lat,Lon\nA,39.1,-75.5\n", "text/csv")
    out = tmp_path / "raw"
    assert dd.main(["--out", str(out)]) == 0
    text = capsys.readouterr().out
    for name in dd.TRACKER_ORDER:
        assert f"{name}: Downloaded" in text
    manifest = json.loads((out / "download_manifest.json").read_text())
    assert len(manifest["files"]) == 11  # 4 CWC + 2 WQP + 1 GEMStat + 4 GRQA
    assert dd.main(["--out", str(out)]) == 0  # a second run keeps everything
    assert "[kept]" in capsys.readouterr().out


def test_select_targets():
    assert dd.select_targets(None, []) == dd.TARGETS
    assert dd.select_targets(["grqa"], []) == ["grqa-info", "grqa-data"]
    assert dd.select_targets(None, ["grqa-data"]) == ["cwc", "wqp", "gemstat", "grqa-info"]
    assert dd.select_targets(["cwc", "wqp"], ["wqp"]) == ["cwc"]


def test_status_word():
    def r(status):
        return dd.Result(source="cwc", dataset="India CWC", local="x", status=status)

    assert dd.status_word([]) == "Not started"
    assert dd.status_word([r("downloaded"), r("present")]) == "Downloaded"
    assert dd.status_word([r("downloaded"), r("failed")]) == "Partial"
    assert dd.status_word([r("failed")]) == "Failed"


def test_manifest_keeps_the_original_fetch_details_when_a_file_is_already_present(tmp_path):
    first = dd.Result(source="cwc", dataset="India CWC", local="india_cwc/a.csv", status="downloaded",
                      url="https://example/a.csv", fetched_at="2026-11-20T01:00:00Z", size=5)
    dd.write_manifest(tmp_path, [first])
    again = dd.Result(source="cwc", dataset="India CWC", local="india_cwc/a.csv", status="present", size=5)
    other = dd.Result(source="cwc", dataset="India CWC", local="india_cwc/b.csv", status="failed")
    path = dd.write_manifest(tmp_path, [again, other])
    files = json.loads(path.read_text())["files"]
    assert [f["local"] for f in files] == ["india_cwc/a.csv"]  # failures are never recorded
    assert files[0]["fetched_at"] == "2026-11-20T01:00:00Z" and files[0]["url"] == "https://example/a.csv"


def test_main_returns_1_and_prints_the_failure(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dd, "WQP_ROOT", server.url)  # no routes: every request is a 404
    code = dd.main(["--out", str(tmp_path / "raw"), "--only", "wqp"])
    text = capsys.readouterr().out
    assert code == 1
    assert "USA Water Quality Portal: Failed" in text and "- FAILED  usa_wqp/wqp_results.csv" in text
