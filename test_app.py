"""quick tests for markus-web/app.py — run from the markus-web dir."""
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.pop("GEMINI_API_KEY", None)

import app  # noqa: E402


def test_no_key():
    out = list(app.query_mirror([], "hello"))
    assert len(out) == 1 and "offline" in out[0].lower(), out
    print("no-key path ok:", out[0][:80])


def test_sse_parsing():
    # fake an sse response body the way streamGenerateContent returns it
    chunks = [
        {"candidates": [{"content": {"parts": [{"text": "friction "}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "is solid."}]}}]},
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode()

    class FakeResp(io.BytesIO):
        def close(self):
            pass

    real_urlopen = app.urllib.request.urlopen
    app.urllib.request.urlopen = lambda req, timeout=60: FakeResp(body)
    try:
        out = list(app._streaming_call("fake-key", {"contents": []}, "fake-model"))
    finally:
        app.urllib.request.urlopen = real_urlopen
    assert out and out[-1] == "friction is solid.", out
    print("sse parsing ok:", out)


def test_spec_loaded():
    assert len(app.SYSTEM_SPEC) > 1000, len(app.SYSTEM_SPEC)
    assert "markus" in app.SYSTEM_SPEC.lower()
    print("spec loaded ok:", len(app.SYSTEM_SPEC), "chars")


def test_probes():
    assert len(app.PROBES) == 12, len(app.PROBES)
    groups = {g for g, _, _ in app.PROBES}
    assert groups == {"technical", "values", "voice", "grief"}, groups
    print("probes ok: 12 across", sorted(groups))


if __name__ == "__main__":
    test_no_key()
    test_sse_parsing()
    test_spec_loaded()
    test_probes()
    print("all tests passed")
