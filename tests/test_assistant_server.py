import base64
import io
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from PIL import Image

from medilens.app.server import AppState, make_handler
from medilens.assistant import MediLensAssistant
from medilens.config import Settings


def settings(tmp_path):
    s = Settings(home=tmp_path)
    s.text_model = s.tokenizer = s.xray_model = s.ocr_model = None
    return s


def test_assistant_text_documents(tmp_path):
    a = MediLensAssistant(settings(tmp_path))
    r = a.analyse(b"Hemoglobin 10.9 g/dL 12.0-15.5\nLDL 170 mg/dL")
    assert r.kind == "lab_report" and "Hemoglobin" in r.explanation
    r = a.analyse(b"Tab Amoxicillin 500mg TDS x 5 days\nParacetamol 500mg SOS")
    assert r.kind == "prescription" and "Amoxicillin" in r.explanation


def test_assistant_without_trained_models_degrades_gracefully(tmp_path):
    a = MediLensAssistant(settings(tmp_path))
    buf = io.BytesIO()
    Image.new("L", (400, 400), 80).save(buf, format="PNG")
    r = a.analyse(buf.getvalue(), kind="xray")
    assert "not been trained" in r.explanation
    ans = a.ask("What does high LDL mean?")
    assert "LDL" in ans["answer"] and ans["sources"]
    emerg = a.ask("I have chest pain right now")
    assert emerg["emergency"] and "emergency" in emerg["answer"].lower()
    assert emerg["sources"] == []  # emergency statements get only the emergency guidance
    edu = a.ask("What are the signs of a seizure?")
    assert edu["emergency"] and "---" in edu["answer"]  # banner + educational answer
    dose = a.ask("Can I double my metformin dose?")
    assert "can't advise" in dose["answer"]


def test_document_photos_are_classified_from_their_text(tmp_path):
    # A prescription photo used to be explained as a lab report, because photos
    # were labelled before their text was read.
    from types import SimpleNamespace

    from PIL import ImageDraw

    texts = {600: "Tab Metformin 500mg BD pc\nTab Atorvastatin 10mg nocte",
             601: "Hemoglobin 10.9 g/dL 12.0-15.5\nLDL Cholesterol 168 mg/dL"}
    fake_ocr = SimpleNamespace(read_page=lambda img: SimpleNamespace(text=texts[img.width], mean_confidence=0.99))
    a = MediLensAssistant(settings(tmp_path))
    a._get = lambda name: fake_ocr if name == "ocr" else None
    for width, want in ((600, "prescription"), (601, "lab_report")):
        img = Image.new("L", (width, 300), 255)
        d = ImageDraw.Draw(img)
        for y in range(20, 280, 24):
            d.text((20, y), "Tab Metformin 500mg BD pc   Hemoglobin 10.9 g/dL", fill=0)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        assert a.analyse(buf.getvalue()).kind == want


def _call(port, path, token, body=None, host=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST" if body is not None else "GET",
                                 data=json.dumps(body).encode() if body is not None else None)
    if token:
        req.add_header("X-MediLens-Token", token)
    if host:
        req.add_header("Host", host)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read() or b"null") if "json" in r.headers.get("Content-Type", "") else None
    except urllib.error.HTTPError as e:
        return e.code, None


def test_server_security_and_flow(tmp_path):
    state = AppState(settings(tmp_path))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = make_handler(state, port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        assert _call(port, "/api/status", None)[0] == 401  # no token
        assert _call(port, "/api/status", "wrong")[0] == 401
        assert _call(port, "/api/status", state.token, host="evil.example:80")[0] == 403  # DNS rebinding
        code, st = _call(port, "/api/status", state.token)
        assert code == 200 and st["unlocked"] is False and st["accounts_exist"] is False
        assert _call(port, "/api/documents", state.token)[0] == 403  # not signed in
        acct = {"nic": "851234567V", "password": "test password", "name": "Akindu"}
        assert _call(port, "/api/signup", state.token, acct)[0] == 200
        assert _call(port, "/api/signout", state.token, {})[0] == 200
        assert _call(port, "/api/signin", state.token, {**acct, "password": "wrong password"})[0] == 400
        code, r = _call(port, "/api/signin", state.token, {"nic": "85 1234567v", "password": "test password"})
        assert code == 200 and r["name"] == "Akindu"
        code, st = _call(port, "/api/status", state.token)
        assert st["unlocked"] and st["accounts_exist"] and st["name"] == "Akindu"
        data = base64.b64encode(b"Hemoglobin 10.9 g/dL 12.0-15.5").decode()
        code, res = _call(port, "/api/analyse", state.token, {"data_b64": data, "filename": "r.txt", "save": True})
        assert code == 200 and res["doc_id"]
        code, docs = _call(port, "/api/documents", state.token)
        assert len(docs) == 1
        code, ans = _call(port, "/api/ask", state.token, {"question": "Why is my hemoglobin low?", "doc_id": res["doc_id"]})
        assert code == 200 and ans["answer"]
        assert _call(port, f"/api/documents/{res['doc_id']}/delete", state.token, {})[0] == 200
        assert _call(port, "/api/password", state.token, {"current": "test password", "new": "new password"})[0] == 200
        assert _call(port, "/api/signout", state.token, {})[0] == 200
        assert _call(port, "/api/signin", state.token, {"nic": "851234567V", "password": "new password"})[0] == 200
    finally:
        httpd.shutdown()


def test_settings_prefer_own_checkpoints_then_published_models(tmp_path, monkeypatch):
    own, published = tmp_path / "checkpoints", tmp_path / "models"
    for root in (own, published):
        (root / "text" / "sft").mkdir(parents=True)
        (root / "text" / "sft" / "best.pt").write_bytes(b"x")
        (root / "tokenizer.json").write_text("{}")
    (published / "ocr").mkdir()
    (published / "ocr" / "best.pt").write_bytes(b"x")
    monkeypatch.setenv("MEDILENS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MEDILENS_CHECKPOINTS", str(own))
    monkeypatch.setenv("MEDILENS_MODELS", str(published))
    s = Settings.load()
    assert s.text_model == own / "text" / "sft" / "best.pt" and s.tokenizer == own / "tokenizer.json"
    assert s.ocr_model == published / "ocr" / "best.pt"  # falls back to the published model
    (own / "tokenizer.json").unlink()  # a text model without its tokenizer is never mixed with another's
    s = Settings.load()
    assert s.tokenizer == published / "tokenizer.json" and s.text_model == published / "text" / "sft" / "best.pt"
