"""The downloader sends the Hub token to huggingface.co only, and drops it on a redirect to another host (V3-PK-008 pilot: gated Nemotron files)."""
import sys, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stream_v1 as sv

HUB = "https://huggingface.co/datasets/nvidia/x/resolve/abc/part.parquet"


def test_token_only_for_the_hub():
    env = {"HF_TOKEN": "tok123\n"}
    assert sv.hf_auth_headers(HUB, env) == {"Authorization": "Bearer tok123"}
    assert sv.hf_auth_headers("https://cdn-lfs.example.com/x", env) == {}
    assert sv.hf_auth_headers("http://huggingface.co/x", env) == {}          # no token over plain http
    assert sv.hf_auth_headers("https://huggingface.co.evil.com/x", env) == {}
    assert sv.hf_auth_headers("/local/file", env) == {}
    assert sv.hf_auth_headers(HUB, {}) == {}
    assert sv.hf_auth_headers(HUB, {"HF_TOKEN": "  "}) == {}


def test_redirect_to_another_host_drops_the_token():
    h = sv._DropAuthOnOtherHost()
    req = urllib.request.Request(HUB, headers={"Authorization": "Bearer t", "User-Agent": "u"})
    other = h.redirect_request(req, None, 302, "Found", {}, "https://cas-bridge.xethub.hf.co/signed?x=1")
    assert other is not None and not other.has_header("Authorization") and other.has_header("User-agent")
    same = h.redirect_request(req, None, 302, "Found", {}, "https://huggingface.co/other/path")
    assert same.has_header("Authorization")
    for url in ("http://huggingface.co/x", "https://huggingface.co:8443/x"):   # downgrade or another port: no token
        assert not h.redirect_request(req, None, 302, "Found", {}, url).has_header("Authorization")


def test_fetch_resumable_sends_the_header(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "tok123")
    seen = {}

    class R:
        status = 200
        headers = {"Content-Length": "3"}
        def __init__(self): self.done = False
        def read(self, n=-1):
            if self.done: return b""
            self.done = True
            return b"abc"
        def getcode(self): return 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def close(self): pass

    def opener(req, timeout=0):
        seen["auth"] = req.get_header("Authorization")
        return R()
    sv.fetch_resumable(HUB, tmp_path / "f", 3, opener=opener, attempts=1, sleep=lambda s: None)
    assert seen["auth"] == "Bearer tok123"
