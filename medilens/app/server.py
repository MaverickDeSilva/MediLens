"""Local web app, standard library only (no third-party web framework, no
telemetry, no CDN assets).

Security measures:
  * binds to 127.0.0.1 only: unreachable from other devices on the network
  * a random per-launch token must accompany every API call, so other
    websites open in your browser cannot talk to the app
  * Host header check (defeats DNS-rebinding attacks)
  * strict Content-Security-Policy: the page cannot load or send anything
    to any other origin
  * the process runs with the offline network guard enabled
"""

from __future__ import annotations

import base64
import json
import re
import secrets
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..assistant import MediLensAssistant
from ..config import Settings
from .. import __version__
from ..privacy.accounts import AccountStore, import_legacy
from ..privacy.offline import enforce_offline
from ..privacy.vault import Vault, VaultError

STATIC = Path(__file__).parent / "static"
MAX_BODY = 30 * 1024 * 1024
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; "
       "connect-src 'self'; form-action 'none'; frame-ancestors 'none'; base-uri 'none'")


class AppState:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.token = secrets.token_urlsafe(32)
        self.assistant = MediLensAssistant(settings)
        self.accounts = AccountStore(settings.home)
        self.vault: Vault | None = None
        self.nic: str | None = None  # kept in memory only while signed in (needed to change the password)
        self.lock = threading.Lock()

    def sign_in(self, vault: Vault, nic: str):
        self.sign_out()
        self.vault, self.nic = vault, nic

    def sign_out(self):
        if self.vault:
            self.vault.lock()
        self.vault = self.nic = None


def make_handler(state: AppState, port: int):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "MediLens"
        sys_version = ""

        def log_message(self, fmt, *args):  # never log request contents
            pass

        # ----------------------------------------------------------- helpers
        def _headers(self, status: int, ctype: str, length: int):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(length))
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def _json(self, obj, status: int = 200):
            body = json.dumps(obj, default=str).encode()
            self._headers(status, "application/json", len(body))
            self.wfile.write(body)

        def _error(self, msg: str, status: int = 400):
            self._json({"error": msg}, status)

        def _host_ok(self) -> bool:
            return self.headers.get("Host", "") in allowed_hosts

        def _authorised(self) -> bool:
            return secrets.compare_digest(self.headers.get("X-MediLens-Token", ""), state.token)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_BODY:
                raise ValueError("File too large (limit 30 MB).")
            return json.loads(self.rfile.read(n) or b"{}")

        def _need_vault(self) -> Vault:
            if state.vault is None:
                raise PermissionError("Please sign in first.")
            return state.vault

        # ------------------------------------------------------------ routes
        def do_GET(self):
            if not self._host_ok():
                return self._error("Bad host", 403)
            if self.path in ("/", "/index.html"):
                html = (STATIC / "index.html").read_text(encoding="utf-8").replace("__TOKEN__", state.token)
                body = html.encode("utf-8")
                self._headers(200, "text/html; charset=utf-8", len(body))
                return self.wfile.write(body)
            if self.path in ("/app.js", "/style.css"):
                body = (STATIC / self.path.lstrip("/")).read_bytes()
                ctype = ("text/javascript" if self.path.endswith(".js") else "text/css") + "; charset=utf-8"
                self._headers(200, ctype, len(body))
                return self.wfile.write(body)
            if not self._authorised():
                return self._error("Unauthorised", 401)
            try:
                if self.path == "/api/status":
                    return self._json({
                        **state.assistant.status(),
                        "version": __version__,
                        "accounts_exist": state.accounts.any(),
                        "unlocked": state.vault is not None,
                        "name": state.vault.get_profile().get("name", "") if state.vault else "",
                        "legacy_vault": Vault.exists(state.settings.vault_dir),
                    })
                if self.path == "/api/documents":
                    return self._json(self._need_vault().list())
                m = re.fullmatch(r"/api/documents/([0-9a-f]{32})", self.path)
                if m:
                    v = self._need_vault()
                    return self._json({"info": v.info(m.group(1)), "analysis": v.get_analysis(m.group(1))})
            except PermissionError as e:
                return self._error(str(e), 403)
            except VaultError as e:
                return self._error(str(e), 404)
            self._error("Not found", 404)

        def do_POST(self):
            if not self._host_ok():
                return self._error("Bad host", 403)
            if not self._authorised():
                return self._error("Unauthorised", 401)
            try:
                body = self._body()
                with state.lock:
                    return self._post(body)
            except PermissionError as e:
                self._error(str(e), 403)
            except (VaultError, ValueError) as e:
                self._error(str(e), 400)
            except Exception:
                self._error("Something went wrong while processing this request.", 500)

        def _post(self, body: dict):
            path = self.path
            if path in ("/api/signup", "/api/signin"):
                nic, pw = str(body.get("nic", "")), str(body.get("password", ""))
                if path == "/api/signup":
                    v = state.accounts.create(nic, pw, str(body.get("name", "")))
                else:
                    v = state.accounts.open(nic, pw)
                state.sign_in(v, nic)
                return self._json({"ok": True, "name": v.get_profile().get("name", "")})
            if path == "/api/signout":
                state.sign_out()
                return self._json({"ok": True})
            if path == "/api/password":
                self._need_vault()
                v = state.accounts.change_password(state.nic, str(body.get("current", "")), str(body.get("new", "")))
                state.sign_in(v, state.nic)
                return self._json({"ok": True})
            if path == "/api/profile":
                v = self._need_vault()
                v.put_profile({**v.get_profile(), "name": " ".join(str(body.get("name", "")).split())[:60]})
                return self._json({"ok": True})
            if path == "/api/import-legacy":
                n = import_legacy(state.settings.vault_dir, str(body.get("passphrase", "")), self._need_vault())
                return self._json({"ok": True, "imported": n})
            if path == "/api/analyse":
                data = base64.b64decode(body["data_b64"])
                a = state.assistant.analyse(data, kind=body.get("kind", "auto"), sex=body.get("sex") or None)
                result = a.to_dict()
                if body.get("save"):
                    v = self._need_vault()
                    doc_id = v.add(data, str(body.get("filename", "document"))[:200], a.kind)
                    v.put_analysis(doc_id, result)
                    result["doc_id"] = doc_id
                return self._json(result)
            if path == "/api/ask":
                doc = None
                if body.get("doc_id"):
                    doc = self._need_vault().get_analysis(body["doc_id"])
                elif body.get("explanation"):
                    doc = {"explanation": str(body["explanation"])[:5000]}
                return self._json(state.assistant.ask(str(body.get("question", ""))[:2000], document=doc))
            m = re.fullmatch(r"/api/documents/([0-9a-f]{32})/delete", path)
            if m:
                self._need_vault().delete(m.group(1))
                return self._json({"ok": True})
            self._error("Not found", 404)

    return Handler


def serve(settings: Settings, port: int = 8765, open_browser: bool = True):
    enforce_offline()
    state = AppState(settings)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state, port))
    url = f"http://127.0.0.1:{port}/"
    print(f"MediLens is running privately on {url}  (Ctrl+C to stop)")
    print("Nothing leaves this computer. Network access is blocked for this process.")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.sign_out()
        httpd.server_close()
