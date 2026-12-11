"""Command-line interface.

    medilens vault init                      create your account (National ID + password)
    medilens analyse report.jpg --save       explain a document (optionally store it)
    medilens vault list | show ID | delete ID
    medilens ask "What does high LDL mean?" [--doc ID]
    medilens serve                           local web app on http://127.0.0.1:8765
    medilens status                          which trained models are available
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from .config import Settings
from .privacy.accounts import AccountStore
from .privacy.offline import enforce_offline
from .privacy.vault import Vault, VaultError


def _credentials(confirm: bool = False) -> tuple[str, str]:
    """National ID and password, from MEDILENS_NIC / MEDILENS_PASSWORD or typed in."""
    nic = os.environ.get("MEDILENS_NIC") or input("National ID: ")
    pw = os.environ.get("MEDILENS_PASSWORD") or getpass.getpass("Password: ")
    if confirm and not os.environ.get("MEDILENS_PASSWORD") and getpass.getpass("Repeat password: ") != pw:
        sys.exit("Passwords do not match.")
    return nic, pw


def _open_vault(s: Settings) -> Vault:
    try:
        return AccountStore(s.home).open(*_credentials())
    except VaultError as e:
        sys.exit(str(e))


def cmd_vault(args, s: Settings):
    accounts = AccountStore(s.home)
    if args.action == "init":
        try:
            nic, pw = _credentials(confirm=True)
            name = os.environ.get("MEDILENS_NAME") or input("Your name (optional): ")
            accounts.create(nic, pw, name)
        except VaultError as e:
            sys.exit(str(e))
        print("Account created. Your documents will be encrypted with your National ID and password.\n"
              "Remember your password: it cannot be recovered, and without it the data is unreadable.")
        return
    if args.action == "passwd":
        nic, pw = _credentials()
        new = getpass.getpass("New password: ")
        if getpass.getpass("Repeat new password: ") != new:
            sys.exit("Passwords do not match.")
        try:
            accounts.change_password(nic, pw, new)
        except VaultError as e:
            sys.exit(str(e))
        print("Password changed.")
        return
    v = _open_vault(s)
    if args.action == "list":
        docs = v.list()
        if not docs:
            print("Vault is empty.")
        for d in docs:
            when = datetime.fromtimestamp(d["created"]).strftime("%Y-%m-%d %H:%M")
            print(f"{d['id']}  {when}  {d['kind']:<12}  {d['name']}")
    elif args.action == "show":
        a = v.get_analysis(args.id)
        print(a["explanation"] if a else "No analysis stored for this document.")
    elif args.action == "delete":
        v.delete(args.id)
        print("Deleted (file overwritten and removed).")
    elif args.action == "export":
        out = Path(args.out or v.info(args.id)["name"])
        out.write_bytes(v.get(args.id))
        print(f"Decrypted copy written to {out}. Delete it when you are done.")


def cmd_analyse(args, s: Settings):
    from .assistant import MediLensAssistant

    data = Path(args.file).read_bytes()
    a = MediLensAssistant(s).analyse(data, kind=args.kind, sex=args.sex)
    if args.json:
        d = a.to_dict()
        d.pop("heatmap_png_b64", None)
        print(json.dumps(d, indent=2, default=str))
    else:
        print(f"[{a.kind}]\n")
        print(a.explanation)
        for w in a.warnings:
            print(f"\nNote: {w}")
        print(f"\n{a.disclaimer}")
    if args.heatmap and a.heatmap_png_b64:
        import base64
        Path(args.heatmap).write_bytes(base64.b64decode(a.heatmap_png_b64))
        print(f"\nHeatmap saved to {args.heatmap}")
    if args.save:
        v = _open_vault(s)
        doc_id = v.add(data, Path(args.file).name, a.kind)
        v.put_analysis(doc_id, a.to_dict())
        print(f"\nSaved to your encrypted vault as {doc_id}")


def cmd_ask(args, s: Settings):
    from .assistant import MediLensAssistant

    doc = None
    if args.doc:
        doc = _open_vault(s).get_analysis(args.doc)
    r = MediLensAssistant(s).ask(args.question, document=doc)
    print(r["answer"])
    if r["sources"]:
        print("\nSources (local knowledge base): " + "; ".join(r["sources"]))


def cmd_status(args, s: Settings):
    from .assistant import MediLensAssistant

    st = MediLensAssistant(s).status()
    print(json.dumps({**st, "data_folder": str(s.home), "accounts_exist": AccountStore(s.home).any()}, indent=2))


def cmd_serve(args, s: Settings):
    from .app.server import serve

    serve(s, port=args.port)


def main(argv=None):
    # Results contain characters such as µ, ≥ and ×; on Windows, output that is
    # redirected to a file would otherwise use the old code page and fail.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="medilens", description="Private, local AI health-literacy assistant.")
    p.add_argument("--home", help="data directory (default ~/.medilens)")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("vault", help="your account and encrypted documents (National ID + password)")
    v.add_argument("action", choices=["init", "list", "show", "delete", "export", "passwd"])
    v.add_argument("id", nargs="?")
    v.add_argument("--out")

    a = sub.add_parser("analyse", aliases=["analyze"], help="explain a lab report, prescription or X-ray")
    a.add_argument("file")
    a.add_argument("--kind", default="auto", choices=["auto", "lab_report", "prescription", "xray"])
    a.add_argument("--sex", choices=["male", "female"], help="selects sex-specific reference ranges")
    a.add_argument("--save", action="store_true", help="store the file + analysis in your encrypted vault")
    a.add_argument("--heatmap", help="for X-rays: write the attention heatmap PNG here")
    a.add_argument("--json", action="store_true")

    q = sub.add_parser("ask", help="ask a health-literacy question")
    q.add_argument("question")
    q.add_argument("--doc", help="vault document id to use as context")

    srv = sub.add_parser("serve", help="run the local web app (127.0.0.1 only)")
    srv.add_argument("--port", type=int, default=8765)

    sub.add_parser("status", help="show which trained models are available")

    args = p.parse_args(argv)
    enforce_offline()  # no network access for the rest of this process
    s = Settings.load()
    if args.home:
        s.home = Path(args.home).expanduser()
    {"vault": cmd_vault, "analyse": cmd_analyse, "analyze": cmd_analyse, "ask": cmd_ask,
     "status": cmd_status, "serve": cmd_serve}[args.cmd](args, s)


if __name__ == "__main__":
    main()
