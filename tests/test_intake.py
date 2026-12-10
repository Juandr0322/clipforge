"""
F67 intake: Dropbox shared folders and YouTube videos of a joined campaign.
Refusals, zip-slip-safe extraction, SHA-256 dedupe, provenance, the real
adapters' requests and command lines (never sent or run), and a socket guard
that proves no test opens a connection. Every intake test uses
get_adapter('mock').
"""
import io
import json
import shutil
import socket
import stat
import subprocess
import threading
import zipfile
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from clipforge.campaigns import CampaignRefused, load_campaigns
from clipforge.capture import FORBIDDEN_OPTIONS
from clipforge.intake import (
    DUPLICATE, DUPLICATE_ITEM, INGEST_FAILED, LIVE_VIDEO, NOT_LISTED,
    NOT_OWNER, PROVENANCE_FILE, IntakeResult, _Run, _take_zip, intake_source,
    read_provenance,
)
from clipforge.intake.adapters import (
    DOWNLOAD_FAILED, TOO_LARGE, DropboxSharedFolder, IntakeError,
    MockAdapter, YouTube, dropbox_download_url, dropbox_key, get_adapter,
    source_id, youtube_video_id,
)
from clipforge.intake.dedupe import INDEX_BAD, INDEX_FILE, load_index

REPO = Path(__file__).resolve().parents[1]
TODAY = date(2026, 12, 10)
SECRET = "rlkeysecret123"
LINK = f"https://www.dropbox.com/scl/fo/abc123/def?rlkey={SECRET}&dl=0"
OTHER_LINK = "https://www.dropbox.com/scl/fo/zzz999/yyy?rlkey=other&dl=0"
VID = "dQw4w9WgXcQ"
YT = f"https://www.youtube.com/watch?v={VID}"
CHANNEL_ID = "UC" + "a" * 22
CAMP = {"id": "brand-x", "platform": "kick", "channels": ["streamer"],
        "brief_url": "https://whop.com/x", "rate_per_1k": 1.0,
        "cap_per_clip": 200, "min_payout": 2, "budget_left": 1500,
        "post_platforms": ["tiktok"], "disclosure_text": "#ad",
        "min_sec": 10, "max_sec": 60, "expires": "2027-06-30",
        "sources": [{"kind": "dropbox", "url": LINK},
                    {"kind": "youtube", "channel": "@MockChannel"},
                    {"kind": "youtube", "channel": CHANNEL_ID}]}


# ---------------------------------------------------------------- guards
@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any socket connection in this module fails the test."""
    def refuse(*a, **k):
        raise AssertionError("a test tried to open a network connection")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def test_socket_guard_is_active():
    with pytest.raises(AssertionError):
        socket.create_connection(("127.0.0.1", 9))
    with pytest.raises(AssertionError):
        socket.getaddrinfo("www.dropbox.com", 443)
    s = socket.socket()
    try:
        with pytest.raises(AssertionError):
            s.connect(("127.0.0.1", 9))
    finally:
        s.close()


# ---------------------------------------------------------------- helpers
def _campaign(ws, **change):
    (ws / "campaigns.json").write_text(
        json.dumps({"campaigns": [{**CAMP, **change}]}), encoding="utf-8")
    return load_campaigns(ws, REPO / "campaigns")[0]


def _zip(files: dict, symlinks=()) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(zipfile.ZipInfo(name), data)
        for name, target in symlinks:
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, target)
    return buf.getvalue()


class FakeIngest:
    """Stands in for ingest.ingest: makes the job dir like ingest does."""

    def __init__(self, fail_on=None):
        self.calls, self.fail_on = [], fail_on

    def __call__(self, src, workspace, job_id=None):
        self.calls.append(job_id)
        job_dir = Path(workspace) / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / f"source{Path(src).suffix}").write_bytes(
            Path(src).read_bytes())
        if self.fail_on and self.fail_on in Path(src).read_bytes():
            (job_dir / "manifest.json").write_text("{}", encoding="utf-8")
            raise RuntimeError(f"probe failed on {src}")
        (job_dir / "manifest.json").write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(job_id=job_id)


def _mock(**kw):
    a = get_adapter("mock")
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def _jobs(ws):
    return sorted(p.name for p in ws.iterdir()
                  if p.is_dir() and p.name != "captures")


def _files_text(ws):
    """Text of every file under the workspace except campaigns.json."""
    out = []
    for p in ws.rglob("*"):
        if p.is_file() and p.name != "campaigns.json":
            out.append(p.read_bytes().decode("utf-8", "replace"))
    return "\n".join(out)


# ---------------------------------------------------------------- links
@pytest.mark.parametrize("url, want", [
    (YT, VID), (f"https://youtu.be/{VID}", VID),
    (f"https://www.youtube.com/shorts/{VID}", VID),
    (f"https://m.youtube.com/live/{VID}", VID),
    (f"http://www.youtube.com/watch?v={VID}", None),
    (f"https://youtube.com.evil.io/watch?v={VID}", None),
    ("https://www.youtube.com/watch?v=short", None),
    ("https://www.youtube.com/@MockChannel", None),
    (f"https://user@www.youtube.com/watch?v={VID}", None),
    (None, None), (5, None), ("", None),
])
def test_youtube_video_id(url, want):
    assert youtube_video_id(url) == want


def test_dropbox_link_helpers():
    assert dropbox_key(LINK) == dropbox_key(LINK.replace("dl=0", "dl=1"))
    assert dropbox_key("https://evil.com/x") is None
    assert dropbox_key(LINK + " x") is None
    d = dropbox_download_url(LINK)
    assert d.endswith("dl=1") and "dl=0" not in d
    sid = source_id(LINK)
    assert sid.startswith("dropbox-") and SECRET not in sid
    assert sid == source_id(LINK.replace("dl=0", "dl=1"))
    assert sid != source_id(OTHER_LINK)


def test_get_adapter():
    assert isinstance(get_adapter("mock"), MockAdapter)
    assert isinstance(get_adapter("real", "dropbox"), DropboxSharedFolder)
    assert isinstance(get_adapter("real", "youtube"), YouTube)
    with pytest.raises(IntakeError):
        get_adapter("real", "ftp")


# ---------------------------------------------------------------- refusals
@pytest.mark.parametrize("change, url, word", [
    ({}, OTHER_LINK, NOT_LISTED),
    ({}, "https://evil.example/video.mp4", NOT_LISTED),
    ({}, "https://www.youtube.com/@MockChannel", NOT_LISTED),
    ({"sources": [{"kind": "dropbox", "url": LINK}]}, YT, NOT_LISTED),
    ({"expires": "2026-12-01"}, LINK, "expired"),
    ({"budget_left": 0}, LINK, "no budget"),
    ({"expires": "2026-12-01"}, YT, "expired"),
])
def test_refused_before_anything_is_fetched(tmp_path, change, url, word):
    c = _campaign(tmp_path, **change)
    a = _mock()
    with pytest.raises(CampaignRefused) as e:
        intake_source(tmp_path, c, url, a, today=TODAY,
                      ingest_fn=FakeIngest())
    msg = str(e.value)
    assert word in msg
    assert "/" not in msg and "\\" not in msg and SECRET not in msg
    assert a.calls == []
    assert _jobs(tmp_path) == []
    assert not (tmp_path / INDEX_FILE).exists()


@pytest.mark.parametrize("handle, channel_id, word", [
    ("@SomeoneElse", None, NOT_OWNER),
    (None, "UC" + "b" * 22, NOT_OWNER),
    (None, None, "could not tell whose video"),
])
def test_youtube_owner_must_be_listed(tmp_path, handle, channel_id, word):
    c = _campaign(tmp_path)
    a = _mock(handle=handle, channel_id=channel_id)
    with pytest.raises(CampaignRefused) as e:
        intake_source(tmp_path, c, YT, a, today=TODAY,
                      ingest_fn=FakeIngest())
    assert word in str(e.value) and "/" not in str(e.value)
    assert [k for k, _ in a.calls] == ["owner"]      # never downloaded
    assert _jobs(tmp_path) == []


@pytest.mark.parametrize("handle, channel_id", [
    ("@mockchannel", None),          # handles match case-insensitively
    (None, CHANNEL_ID),
])
def test_youtube_listed_owner_makes_a_job(tmp_path, handle, channel_id):
    c = _campaign(tmp_path)
    a = _mock(handle=handle, channel_id=channel_id)
    r = intake_source(tmp_path, c, f"https://youtu.be/{VID}", a, today=TODAY,
                      ingest_fn=FakeIngest())
    assert len(r.jobs) == 1 and r.failed == []
    p = read_provenance(tmp_path / r.jobs[0])
    assert p["kind"] == "youtube" and p["item"] == VID
    assert p["url"] == YT and p["channel"] in ("@MockChannel", CHANNEL_ID)
    # yt-dlp got the canonical single-video link
    assert ("download", YT) in a.calls


def test_wrong_real_adapter_for_kind(tmp_path):
    c = _campaign(tmp_path)
    with pytest.raises(IntakeError):
        intake_source(tmp_path, c, YT, DropboxSharedFolder(), today=TODAY,
                      ingest_fn=FakeIngest())


# ---------------------------------------------------------------- dropbox
def test_dropbox_folder_makes_jobs_with_provenance(tmp_path):
    c = _campaign(tmp_path, profile="togi")
    a = _mock(dropbox_payload=_zip({"Clips/a.mp4": b"video A",
                                    "Clips/b.MOV": b"video B"}))
    r = intake_source(tmp_path, c, LINK, a, today=TODAY,
                      ingest_fn=FakeIngest())
    assert len(r.jobs) == 2 and r.skipped == {} and r.failed == []
    # the adapter was asked for the dl=1 download
    (kind, url), = a.calls
    assert kind == "download" and url.endswith("dl=1")
    items = set()
    for job in r.jobs:
        jd = tmp_path / job
        camp = json.loads((jd / "campaign.json").read_text(encoding="utf-8"))
        assert camp["id"] == "brand-x" and "profile" in camp
        assert "sources" not in camp["campaign"]
        p = json.loads((jd / PROVENANCE_FILE).read_text(encoding="utf-8"))
        assert set(p) >= {"kind", "url", "item", "channel", "sha256",
                          "fetched_at", "campaign"}
        assert p["kind"] == "dropbox" and p["campaign"] == "brand-x"
        assert p["url"] == source_id(LINK) and p["channel"] is None
        assert job.endswith(p["sha256"][:12])
        items.add(p["item"])
    assert items == {"Clips/a.mp4", "Clips/b.MOV"}
    # the shared link is written nowhere but campaigns.json
    text = _files_text(tmp_path)
    assert SECRET not in text and "scl/fo" not in text
    assert SECRET not in json.dumps(r.to_json())


def test_dropbox_direct_file_link(tmp_path):
    c = _campaign(tmp_path)
    a = _mock(dropbox_payload=b"plain video bytes", dropbox_name="Ep 1.mp4")
    r = intake_source(tmp_path, c, LINK, a, today=TODAY,
                      ingest_fn=FakeIngest())
    assert len(r.jobs) == 1
    assert read_provenance(tmp_path / r.jobs[0])["item"] == "Ep 1.mp4"
    a2 = _mock(dropbox_payload=b"other", dropbox_name="notes.txt")
    r2 = intake_source(tmp_path, c, LINK, a2, today=TODAY,
                       ingest_fn=FakeIngest())
    assert r2.jobs == [] and r2.skipped == {"not_video": 1}


def test_dropbox_direct_file_name_cannot_traverse(tmp_path):
    c = _campaign(tmp_path)
    a = _mock(dropbox_payload=b"evil bytes",
              dropbox_name="..\\..\\..\\evil.mp4")
    r = intake_source(tmp_path, c, LINK, a, today=TODAY,
                      ingest_fn=FakeIngest())
    assert read_provenance(tmp_path / r.jobs[0])["item"] == "evil.mp4"
    assert not (tmp_path.parent / "evil.mp4").exists()
    assert not list(tmp_path.parent.glob("evil*"))


def test_zip_slip_symlinks_and_junk_are_skipped(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    c = _campaign(ws)
    payload = _zip({
        "../escape.mp4": b"1", "a/../../escape2.mp4": b"2",
        "/abs/escape3.mp4": b"3", "C:/win/escape4.mp4": b"4",
        "..\\escape5.mp4": b"5", "notes.txt": b"6", "big.mp4": b"x" * 64,
        "ok/good.mp4": b"good video"},
        symlinks=[("link.mp4", "/etc/passwd")])
    a = _mock(dropbox_payload=payload)
    r = intake_source(ws, c, LINK, a, today=TODAY, max_file_bytes=32,
                      ingest_fn=FakeIngest())
    assert len(r.jobs) == 1
    assert read_provenance(ws / r.jobs[0])["item"] == "ok/good.mp4"
    assert r.skipped == {"unsafe_path": 5, "symlink": 1, "not_video": 1,
                         "too_large": 1}
    for p in tmp_path.rglob("*escape*"):
        pytest.fail(f"extracted outside: {p}")
    # the temp dir is gone
    assert list((ws / "captures").iterdir()) == []


def test_zip_member_lying_about_size_is_skipped(tmp_path, monkeypatch):
    c = _campaign(tmp_path)
    a = _mock(dropbox_payload=_zip({"a.mp4": b"y" * 100, "b.mp4": b"ok"}))
    real = zipfile.ZipFile.infolist

    def lying(self):
        out = real(self)
        out[0].file_size = 1          # header says 1 byte, data has 100
        return out
    monkeypatch.setattr(zipfile.ZipFile, "infolist", lying)
    r = intake_source(tmp_path, c, LINK, a, today=TODAY, max_file_bytes=50,
                      ingest_fn=FakeIngest())
    assert len(r.jobs) == 1 and r.skipped == {"corrupt": 1}
    assert list((tmp_path / "captures").iterdir()) == []


def test_copy_member_stops_past_the_cap(tmp_path):
    from clipforge.intake import _copy_member

    class Z:
        def open(self, info):
            return io.BytesIO(b"w" * 5000)
    out = tmp_path / "m.mp4"
    assert _copy_member(Z(), None, out, 1000) is None
    assert not out.exists()
    assert _copy_member(Z(), None, out, 5000) == 5000
    assert out.stat().st_size == 5000


def test_download_over_cap_is_refused(tmp_path):
    c = _campaign(tmp_path)
    a = _mock(dropbox_payload=b"z" * 100, dropbox_name="a.mp4")
    with pytest.raises(IntakeError) as e:
        intake_source(tmp_path, c, LINK, a, today=TODAY, max_bytes=10,
                      ingest_fn=FakeIngest())
    assert str(e.value) == TOO_LARGE
    assert _jobs(tmp_path) == []
    assert list((tmp_path / "captures").iterdir()) == []


def test_temp_dir_removed_when_download_fails(tmp_path):
    c = _campaign(tmp_path)

    class Broken(MockAdapter):
        def download(self, url, dest, max_bytes):
            (Path(dest) / "partial").write_bytes(b"x")
            raise IntakeError(DOWNLOAD_FAILED)
    with pytest.raises(IntakeError):
        intake_source(tmp_path, c, LINK, Broken(), today=TODAY,
                      ingest_fn=FakeIngest())
    assert list((tmp_path / "captures").iterdir()) == []


# ---------------------------------------------------------------- dedupe
def test_same_bytes_from_two_sources_make_one_job(tmp_path):
    c = _campaign(tmp_path)
    a = _mock(dropbox_payload=_zip({"x.mp4": b"same bytes",
                                    "copy/x.mp4": b"same bytes"}),
              youtube_payload=b"same bytes")
    ing = FakeIngest()
    r1 = intake_source(tmp_path, c, LINK, a, today=TODAY, ingest_fn=ing)
    assert len(r1.jobs) == 1
    assert [d["reason"] for d in r1.duplicates] == [DUPLICATE]
    r2 = intake_source(tmp_path, c, YT, a, today=TODAY, ingest_fn=ing)
    assert r2.jobs == [] and r2.duplicates[0]["job_id"] == r1.jobs[0]
    assert len(ing.calls) == 1 and len(_jobs(tmp_path)) == 1
    idx = load_index(tmp_path)
    assert list(idx["sha256"].values()) == r1.jobs
    assert all(k.startswith("brand-x:") for k in idx["sha256"])
    assert idx["items"] == {f"brand-x:youtube:{VID}": r1.jobs[0]}


def test_rerun_is_a_no_op(tmp_path):
    c = _campaign(tmp_path)
    a = _mock(dropbox_payload=_zip({"a.mp4": b"A", "b.mp4": b"B"}))
    ing = FakeIngest()
    r1 = intake_source(tmp_path, c, LINK, a, today=TODAY, ingest_fn=ing)
    snap = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    r2 = intake_source(tmp_path, c, LINK, a, today=TODAY, ingest_fn=ing)
    assert len(r1.jobs) == 2 and r2.jobs == []
    assert len(r2.duplicates) == 2 and len(ing.calls) == 2
    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert after == snap
    # YouTube: a re-run does not even download again
    y = _mock()
    intake_source(tmp_path, c, YT, y, today=TODAY, ingest_fn=ing)
    r3 = intake_source(tmp_path, c, YT, y, today=TODAY, ingest_fn=ing)
    assert r3.duplicates[0]["reason"] == DUPLICATE_ITEM
    assert [k for k, _ in y.calls].count("download") == 1


def test_deleted_job_can_be_ingested_again(tmp_path):
    c = _campaign(tmp_path)
    a = _mock(dropbox_payload=_zip({"a.mp4": b"A"}))
    r1 = intake_source(tmp_path, c, LINK, a, today=TODAY,
                       ingest_fn=FakeIngest())
    shutil.rmtree(tmp_path / r1.jobs[0])
    r2 = intake_source(tmp_path, c, LINK, a, today=TODAY,
                       ingest_fn=FakeIngest())
    assert r2.jobs == r1.jobs


def test_index_written_under_job_lock_with_os_replace(tmp_path, monkeypatch):
    from clipforge.intake import dedupe
    c = _campaign(tmp_path)
    locked, replaced = [], []
    real_lock, real_replace = dedupe.job_lock, dedupe.replace_with_retry

    def spy_lock(path):
        locked.append(Path(path).name)
        return real_lock(path)

    def spy_replace(tmp, dest):
        replaced.append((Path(tmp).name, Path(dest).name))
        real_replace(tmp, dest)
    monkeypatch.setattr(dedupe, "job_lock", spy_lock)
    monkeypatch.setattr(dedupe, "replace_with_retry", spy_replace)
    intake_source(tmp_path, c, LINK, _mock(), today=TODAY,
                  ingest_fn=FakeIngest())
    assert set(locked) == {INDEX_FILE}
    assert replaced and all(d == INDEX_FILE and t.endswith(".tmp")
                            and t != d for t, d in replaced)


def test_concurrent_intakes_lose_no_index_entry(tmp_path):
    c = _campaign(tmp_path)
    errors = []

    def one(n):
        try:
            a = _mock(dropbox_payload=_zip({f"{n}.mp4": f"v{n}".encode()}))
            intake_source(tmp_path, c, LINK, a, today=TODAY,
                          ingest_fn=FakeIngest())
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    ts = [threading.Thread(target=one, args=(n,)) for n in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert errors == []
    assert len(load_index(tmp_path)["sha256"]) == 8


@pytest.mark.parametrize("text", [
    "not json", "[]", '{"sha256": []}', '{"sha256": {"abc": "job"}}',
    '{"sha256": {"' + "a" * 64 + '": "../x"}}',
])
def test_junk_index_is_refused(tmp_path, text):
    c = _campaign(tmp_path)
    (tmp_path / INDEX_FILE).write_text(text, encoding="utf-8")
    with pytest.raises(IntakeError) as e:
        intake_source(tmp_path, c, LINK, _mock(), today=TODAY,
                      ingest_fn=FakeIngest())
    assert str(e.value) == INDEX_BAD
    assert _jobs(tmp_path) == []


# ---------------------------------------------------------------- failures
def test_failed_ingest_leaves_no_half_job(tmp_path):
    c = _campaign(tmp_path)
    a = _mock(dropbox_payload=_zip({"bad.mp4": b"BROKEN", "ok.mp4": b"ok"}))
    r = intake_source(tmp_path, c, LINK, a, today=TODAY,
                      ingest_fn=FakeIngest(fail_on=b"BROKEN"))
    assert r.failed == [{"item": "bad.mp4", "error": INGEST_FAILED}]
    assert len(r.jobs) == 1 and _jobs(tmp_path) == r.jobs
    assert len(load_index(tmp_path)["sha256"]) == 1
    assert "/" not in INGEST_FAILED


def test_real_ingest_failure_on_junk_bytes(tmp_path):
    if not shutil.which("ffprobe"):
        pytest.skip("ffprobe not installed")
    c = _campaign(tmp_path)
    a = _mock(dropbox_payload=_zip({"junk.mp4": b"not a video at all"}))
    r = intake_source(tmp_path, c, LINK, a, today=TODAY)
    assert r.failed == [{"item": "junk.mp4", "error": INGEST_FAILED}]
    assert _jobs(tmp_path) == [] and r.jobs == []


def test_real_ingest_of_a_small_video(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    src = tmp_path / "src.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=15:d=6",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(src)], check=True)
    ws = tmp_path / "ws"
    ws.mkdir()
    c = _campaign(ws)
    a = _mock(dropbox_payload=_zip({"Stream/vod.mp4": src.read_bytes()}))
    r = intake_source(ws, c, LINK, a, today=TODAY)
    assert len(r.jobs) == 1
    m = json.loads((ws / r.jobs[0] / "manifest.json").read_text(
        encoding="utf-8"))
    assert m["job_id"] == r.jobs[0]
    assert (ws / r.jobs[0] / "proxy.mp4").exists()
    assert read_provenance(ws / r.jobs[0])["item"] == "Stream/vod.mp4"


def test_read_provenance_junk(tmp_path):
    assert read_provenance(tmp_path) is None
    (tmp_path / PROVENANCE_FILE).write_text("[1]", encoding="utf-8")
    assert read_provenance(tmp_path) is None
    (tmp_path / PROVENANCE_FILE).write_text("{bad", encoding="utf-8")
    assert read_provenance(tmp_path) is None


# ---------------------------------------------------------------- real Dropbox
def _transport(seen, responses):
    def handler(request):
        seen.append(request)
        return responses.pop(0)(request)
    return httpx.MockTransport(handler)


def test_dropbox_request_has_dl1_and_no_auth_or_cookie(tmp_path):
    seen = []
    t = _transport(seen, [
        lambda r: httpx.Response(302, headers={
            "location": "https://uc123.dl.dropboxusercontent.com/zip/x",
            "set-cookie": "t=abc; Path=/; Domain=.dropbox.com"}),
        lambda r: httpx.Response(200, content=b"zipdata", headers={
            "content-disposition": 'attachment; filename="Clips.zip"'}),
    ])
    d = DropboxSharedFolder(transport=t).download(LINK, tmp_path, 1000)
    assert d.path.read_bytes() == b"zipdata" and d.name == "Clips.zip"
    first, second = seen
    assert dict(first.url.params)["dl"] == "1"
    for r in seen:
        for h in ("authorization", "cookie", "proxy-authorization"):
            assert h not in r.headers
    assert second.url.host == "uc123.dl.dropboxusercontent.com"


@pytest.mark.parametrize("responses", [
    [lambda r: httpx.Response(302, headers={
        "location": "https://evil.example/steal"})],
    [lambda r: httpx.Response(302, headers={
        "location": "http://dl.dropboxusercontent.com/x"})],
    [lambda r: httpx.Response(404)],
    [lambda r: httpx.Response(302, headers={
        "location": "https://www.dropbox.com/loop"})] * 7,
])
def test_dropbox_bad_responses_are_a_fixed_sentence(tmp_path, responses):
    t = _transport([], list(responses))
    with pytest.raises(IntakeError) as e:
        DropboxSharedFolder(transport=t).download(LINK, tmp_path, 1000)
    assert str(e.value) == DOWNLOAD_FAILED
    assert list(tmp_path.iterdir()) == []


def test_dropbox_network_error_never_shows_the_link(tmp_path):
    def handler(request):
        raise httpx.ConnectError(f"cannot reach {request.url}")
    with pytest.raises(IntakeError) as e:
        DropboxSharedFolder(transport=httpx.MockTransport(handler)).download(
            LINK, tmp_path, 1000)
    assert SECRET not in str(e.value) and "dropbox.com" not in str(e.value)
    assert e.value.__cause__ is None and e.value.__context__ is None


@pytest.mark.parametrize("headers", [{"content-length": "5000"}, {}])
def test_dropbox_size_cap_while_streaming(tmp_path, headers):
    def handler(request):
        return httpx.Response(200, headers=headers,
                              stream=httpx.ByteStream(b"q" * 5000))
    with pytest.raises(IntakeError) as e:
        DropboxSharedFolder(transport=httpx.MockTransport(handler)).download(
            LINK, tmp_path, 1000)
    assert str(e.value) == TOO_LARGE
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- real yt-dlp
class FakeRun:
    def __init__(self, stdout="", code=0, make=None):
        self.cmds, self.stdout, self.code, self.make = [], stdout, code, make

    def __call__(self, cmd, **kw):
        self.cmds.append((cmd, kw))
        if self.make:
            Path(cmd[cmd.index("-o") + 1]).write_bytes(self.make)
        return SimpleNamespace(returncode=self.code, stdout=self.stdout)


def test_youtube_commands_never_log_in():
    for cmd in (YouTube.owner_command(YT),
                YouTube.download_command(YT, Path("out.mp4"), 1000)):
        assert not any(a.split("=")[0] in FORBIDDEN_OPTIONS for a in cmd)
        assert "--ignore-config" in cmd and "--no-playlist" in cmd
        assert cmd[-2:] == ["--", YT]
    dl = YouTube.download_command(YT, Path("o"), 1000)
    assert "--max-filesize" in dl
    assert dl[dl.index("--match-filter") + 1] == "!is_live"
    assert "live_status" in YouTube.owner_command(YT)


def test_youtube_owner_and_download_through_runner(tmp_path):
    run = FakeRun(stdout=f"{VID}\n{CHANNEL_ID}\n@MockChannel\nnot_live\n")
    yt = YouTube(runner=run, finder=lambda name: "/opt/yt-dlp")
    o = yt.owner(YT)
    assert (o.video_id, o.channel_id, o.handle) == (VID, CHANNEL_ID,
                                                    "@MockChannel")
    cmd, kw = run.cmds[0]
    assert cmd[0] == "/opt/yt-dlp" and kw["encoding"] == "utf-8"
    assert o.live_status == "not_live"
    assert YouTube(runner=FakeRun(stdout="NA\nNA\nNA\nNA\n"),
                   finder=lambda n: "x").owner(YT).handle is None
    assert YouTube(runner=FakeRun(code=1), finder=lambda n: "x").owner(YT) \
        is None
    d = YouTube(runner=FakeRun(make=b"vid"), finder=lambda n: "x").download(
        YT, tmp_path, 1000)
    assert d.path.read_bytes() == b"vid"
    with pytest.raises(IntakeError):
        YouTube(runner=FakeRun(code=1), finder=lambda n: "x").download(
            YT, tmp_path, 1000)


def test_youtube_missing_tool_and_timeout():
    with pytest.raises(IntakeError) as e:
        YouTube(finder=lambda n: None).owner(YT)
    assert "pip install yt-dlp" in str(e.value)

    def slow(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1)
    with pytest.raises(IntakeError) as e:
        YouTube(runner=slow, finder=lambda n: "x").owner(YT)
    assert str(e.value) == DOWNLOAD_FAILED
    assert e.value.__context__ is None       # the command holds the link


# ---------------------------------------------------------------- fix round 1
def test_zip_bomb_member_is_skipped(tmp_path):
    c = _campaign(tmp_path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("bomb.mp4", b"\0" * 200_000)       # ratio ~ 1000
        z.writestr("ok.mp4", bytes(range(256)) * 4)
    r = intake_source(tmp_path, c, LINK, _mock(dropbox_payload=buf.getvalue()),
                      today=TODAY, ingest_fn=FakeIngest())
    assert len(r.jobs) == 1 and r.skipped == {"compression_ratio": 1}


def test_total_extracted_bytes_are_capped(tmp_path):
    c = _campaign(tmp_path)
    zp = tmp_path / "in.zip"
    zp.write_bytes(_zip({"a.mp4": b"a" * 40, "b.mp4": b"b" * 40,
                         "c.mp4": b"c" * 40}))
    tmp = tmp_path / "t"
    tmp.mkdir()
    res = IntakeResult(kind="dropbox", source="s", campaign=c.id)
    _take_zip(_Run(tmp_path, c, res, FakeIngest()), zp, tmp, {}, 100, 100)
    assert len(res.jobs) == 2 and res.skipped == {"too_large": 1}


def test_disk_error_while_copying_is_a_fixed_sentence(tmp_path, monkeypatch):
    c = _campaign(tmp_path)

    def broken(self, n=-1):
        raise OSError(f"disk full writing {tmp_path}")
    monkeypatch.setattr(zipfile.ZipExtFile, "read", broken)
    with pytest.raises(IntakeError) as e:
        intake_source(tmp_path, c, LINK, _mock(), today=TODAY,
                      ingest_fn=FakeIngest())
    assert str(e.value) == DOWNLOAD_FAILED
    assert e.value.__context__ is None
    assert list((tmp_path / "captures").iterdir()) == []
    assert _jobs(tmp_path) == []


def test_copy_member_removes_partial_file_on_error(tmp_path):
    from clipforge.intake import _copy_member

    class Src(io.BytesIO):
        def read(self, n=-1):
            if self.tell():
                raise OSError("boom")
            return super().read(10)

    class Z:
        def open(self, info):
            return Src(b"x" * 100)
    out = tmp_path / "m.mp4"
    with pytest.raises(OSError):
        _copy_member(Z(), None, out, 1000)
    assert not out.exists()


def test_httpx_loggers_never_log_urls():
    import logging
    from clipforge.intake import adapters
    assert adapters.logging is logging
    for name in ("httpx", "httpcore"):
        assert logging.getLogger(name).level == logging.WARNING


@pytest.mark.parametrize("status", ["is_live", "is_upcoming"])
def test_live_or_upcoming_video_is_refused(tmp_path, status):
    c = _campaign(tmp_path)
    a = _mock(live_status=status)
    with pytest.raises(CampaignRefused) as e:
        intake_source(tmp_path, c, YT, a, today=TODAY,
                      ingest_fn=FakeIngest())
    assert str(e.value) == LIVE_VIDEO
    assert [k for k, _ in a.calls] == ["owner"]


def test_take_checks_the_video_key_under_the_lock(tmp_path):
    """Two intakes of one video that both passed the early check (different
    bytes, same video id) still make one job."""
    c = _campaign(tmp_path)
    res = IntakeResult(kind="youtube", source=YT, campaign=c.id)
    run = _Run(tmp_path, c, res, FakeIngest())
    key = f"{c.id}:youtube:{VID}"
    for n, data in enumerate((b"first download", b"second download")):
        f = tmp_path / f"v{n}.mp4"
        f.write_bytes(data)
        run.take(f, VID, {"kind": "youtube"}, key)
    assert len(res.jobs) == 1
    assert res.duplicates[0]["reason"] == DUPLICATE_ITEM


def test_records_exist_before_ingest_marks_the_job(tmp_path):
    c = _campaign(tmp_path)
    seen = []

    class Checking(FakeIngest):
        def __call__(self, src, workspace, job_id=None):
            jd = Path(workspace) / job_id
            seen.append(((jd / "campaign.json").exists(),
                         (jd / PROVENANCE_FILE).exists(),
                         (jd / "manifest.json").exists()))
            return super().__call__(src, workspace, job_id)
    intake_source(tmp_path, c, LINK, _mock(), today=TODAY,
                  ingest_fn=Checking())
    assert seen == [(True, True, False)]


def test_crash_between_steps_never_leaves_a_job_without_records(
        tmp_path, monkeypatch):
    import clipforge.intake as intake_mod
    c = _campaign(tmp_path)
    # crash after ingest, before the index is saved
    real_save = intake_mod.save_index

    def crash(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(intake_mod, "save_index", crash)
    with pytest.raises(KeyboardInterrupt):
        intake_source(tmp_path, c, LINK, _mock(), today=TODAY,
                      ingest_fn=FakeIngest())
    (job,) = _jobs(tmp_path)
    for f in ("manifest.json", "campaign.json", PROVENANCE_FILE):
        assert (tmp_path / job / f).exists()
    # crash in ingest itself: no manifest, so not a job; a re-run finishes
    monkeypatch.setattr(intake_mod, "save_index", real_save)
    shutil.rmtree(tmp_path / job)

    class Dies(FakeIngest):
        def __call__(self, src, workspace, job_id=None):
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        intake_source(tmp_path, c, LINK, _mock(), today=TODAY,
                      ingest_fn=Dies())
    assert not (tmp_path / job / "manifest.json").exists()
    r = intake_source(tmp_path, c, LINK, _mock(), today=TODAY,
                      ingest_fn=FakeIngest())
    assert r.jobs == [job]
    assert read_provenance(tmp_path / job)["campaign"] == c.id


def test_dedupe_is_per_campaign(tmp_path):
    camps = [{**CAMP, "id": "camp-a"}, {**CAMP, "id": "camp-b"}]
    (tmp_path / "campaigns.json").write_text(
        json.dumps({"campaigns": camps}), encoding="utf-8")
    a, b = load_campaigns(tmp_path)
    ra = intake_source(tmp_path, a, LINK, _mock(), today=TODAY,
                       ingest_fn=FakeIngest())
    rb = intake_source(tmp_path, b, LINK, _mock(), today=TODAY,
                       ingest_fn=FakeIngest())
    assert len(ra.jobs) == len(rb.jobs) == 1 and ra.jobs != rb.jobs
    cb = json.loads((tmp_path / rb.jobs[0] / "campaign.json").read_text(
        encoding="utf-8"))
    assert cb["id"] == "camp-b"
    again = intake_source(tmp_path, b, LINK, _mock(), today=TODAY,
                          ingest_fn=FakeIngest())
    assert again.jobs == [] and again.duplicates[0]["job_id"] == rb.jobs[0]
