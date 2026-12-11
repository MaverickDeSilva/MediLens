"""Encrypted, local-only storage for personal medical documents.

Design
------
* A random 256-bit data-encryption key (DEK) encrypts every document and the
  document index with AES-256-GCM (authenticated: tampering is detected).
* The DEK is itself encrypted ("wrapped") with a key derived from the user's
  passphrase via scrypt, so changing the passphrase only re-wraps the DEK.
* Each blob's id is bound into the ciphertext as associated data, so files
  cannot be swapped or renamed undetected.
* Nothing ever leaves the machine; files are created with owner-only
  permissions. The passphrase is never stored.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
import uuid
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

VAULT_VERSION = 1
SCRYPT_N = 2**15
SCRYPT_R = 8
SCRYPT_P = 1
NONCE_BYTES = 12


class VaultError(Exception):
    pass


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def _unb64(s: str) -> bytes:
    return base64.b64decode(s.encode())


def _derive_kek(passphrase: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return Scrypt(salt=salt, length=32, n=n, r=r, p=p).derive(passphrase.encode("utf-8"))


def _seal(key: bytes, plaintext: bytes, aad: bytes) -> bytes:
    nonce = secrets.token_bytes(NONCE_BYTES)
    return nonce + AESGCM(key).encrypt(nonce, plaintext, aad)


def _open(key: bytes, blob: bytes, aad: bytes) -> bytes:
    return AESGCM(key).decrypt(blob[:NONCE_BYTES], blob[NONCE_BYTES:], aad)


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _shred(path: Path) -> None:
    """Best-effort overwrite before delete. (SSDs may keep old copies; the
    data is encrypted anyway, so a leftover block is unreadable without the key.)"""
    try:
        size = path.stat().st_size
        with open(path, "r+b") as f:
            f.write(secrets.token_bytes(size))
            f.flush()
            os.fsync(f.fileno())
    except OSError:
        pass
    path.unlink(missing_ok=True)


class Vault:
    def __init__(self, root: Path, dek: bytes, header: dict):
        self.root = Path(root)
        self._dek: bytes | None = dek
        self._header = header
        self._index = self._load_index()

    # ------------------------------------------------------------------ setup
    @staticmethod
    def exists(root: Path) -> bool:
        return (Path(root) / "vault.json").exists()

    @classmethod
    def create(cls, root: Path, passphrase: str) -> "Vault":
        root = Path(root)
        if cls.exists(root):
            raise VaultError(f"A vault already exists at {root}")
        if len(passphrase) < 8:
            raise VaultError("Use a passphrase of at least 8 characters.")
        root.mkdir(parents=True, exist_ok=True)
        os.chmod(root, 0o700)
        (root / "blobs").mkdir(mode=0o700, exist_ok=True)
        salt = secrets.token_bytes(16)
        kek = _derive_kek(passphrase, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P)
        dek = secrets.token_bytes(32)
        header = {
            "version": VAULT_VERSION,
            "kdf": {"name": "scrypt", "n": SCRYPT_N, "r": SCRYPT_R, "p": SCRYPT_P, "salt": _b64(salt)},
            "wrapped_dek": _b64(_seal(kek, dek, b"medilens:dek")),
            "created": time.time(),
        }
        _atomic_write(root / "vault.json", json.dumps(header, indent=2).encode())
        v = cls(root, dek, header)
        v._save_index()
        return v

    @classmethod
    def open(cls, root: Path, passphrase: str) -> "Vault":
        root = Path(root)
        if not cls.exists(root):
            raise VaultError(f"No vault at {root}. Create one first.")
        header = json.loads((root / "vault.json").read_text(encoding="utf-8"))
        kdf = header["kdf"]
        kek = _derive_kek(passphrase, _unb64(kdf["salt"]), kdf["n"], kdf["r"], kdf["p"])
        try:
            dek = _open(kek, _unb64(header["wrapped_dek"]), b"medilens:dek")
        except InvalidTag:
            raise VaultError("Wrong passphrase (or the vault file was modified).") from None
        return cls(root, dek, header)

    # ------------------------------------------------------------------ index
    def _key(self) -> bytes:
        if self._dek is None:
            raise VaultError("Vault is locked.")
        return self._dek

    def _load_index(self) -> dict:
        p = self.root / "index.enc"
        if not p.exists():
            return {}
        try:
            return json.loads(_open(self._key(), p.read_bytes(), b"medilens:index"))
        except InvalidTag:
            raise VaultError("Vault index is corrupted or was tampered with.") from None

    def _save_index(self) -> None:
        data = json.dumps(self._index).encode()
        _atomic_write(self.root / "index.enc", _seal(self._key(), data, b"medilens:index"))

    # ------------------------------------------------------------- documents
    def add(self, data: bytes, name: str, kind: str = "document", meta: dict | None = None) -> str:
        doc_id = uuid.uuid4().hex
        aad = f"medilens:blob:{doc_id}".encode()
        _atomic_write(self.root / "blobs" / f"{doc_id}.enc", _seal(self._key(), data, aad))
        self._index[doc_id] = {
            "id": doc_id,
            "name": name,
            "kind": kind,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "created": time.time(),
            "meta": meta or {},
            "has_analysis": False,
        }
        self._save_index()
        return doc_id

    def get(self, doc_id: str) -> bytes:
        self._require(doc_id)
        aad = f"medilens:blob:{doc_id}".encode()
        try:
            return _open(self._key(), (self.root / "blobs" / f"{doc_id}.enc").read_bytes(), aad)
        except InvalidTag:
            raise VaultError(f"Document {doc_id} is corrupted or was tampered with.") from None

    def info(self, doc_id: str) -> dict:
        self._require(doc_id)
        return dict(self._index[doc_id])

    def list(self) -> list[dict]:
        return sorted((dict(v) for v in self._index.values()), key=lambda d: d["created"], reverse=True)

    def delete(self, doc_id: str) -> None:
        self._require(doc_id)
        for suffix in (".enc", ".analysis.enc"):
            p = self.root / "blobs" / f"{doc_id}{suffix}"
            if p.exists():
                _shred(p)
        del self._index[doc_id]
        self._save_index()

    def put_analysis(self, doc_id: str, analysis: dict) -> None:
        self._require(doc_id)
        aad = f"medilens:analysis:{doc_id}".encode()
        blob = _seal(self._key(), json.dumps(analysis, default=str).encode(), aad)
        _atomic_write(self.root / "blobs" / f"{doc_id}.analysis.enc", blob)
        self._index[doc_id]["has_analysis"] = True
        self._save_index()

    def get_analysis(self, doc_id: str) -> dict | None:
        self._require(doc_id)
        p = self.root / "blobs" / f"{doc_id}.analysis.enc"
        if not p.exists():
            return None
        aad = f"medilens:analysis:{doc_id}".encode()
        return json.loads(_open(self._key(), p.read_bytes(), aad))

    # -------------------------------------------------------------- profile
    def put_profile(self, profile: dict) -> None:
        """Small encrypted record about the vault's owner (e.g. their name)."""
        blob = _seal(self._key(), json.dumps(profile).encode(), b"medilens:profile")
        _atomic_write(self.root / "profile.enc", blob)

    def get_profile(self) -> dict:
        p = self.root / "profile.enc"
        if not p.exists():
            return {}
        try:
            return json.loads(_open(self._key(), p.read_bytes(), b"medilens:profile"))
        except InvalidTag:
            raise VaultError("Profile is corrupted or was tampered with.") from None

    # ---------------------------------------------------------------- admin
    def change_passphrase(self, new_passphrase: str) -> None:
        if len(new_passphrase) < 8:
            raise VaultError("Use a passphrase of at least 8 characters.")
        salt = secrets.token_bytes(16)
        kek = _derive_kek(new_passphrase, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P)
        self._header["kdf"] = {"name": "scrypt", "n": SCRYPT_N, "r": SCRYPT_R, "p": SCRYPT_P, "salt": _b64(salt)}
        self._header["wrapped_dek"] = _b64(_seal(kek, self._key(), b"medilens:dek"))
        _atomic_write(self.root / "vault.json", json.dumps(self._header, indent=2).encode())

    def lock(self) -> None:
        """Drop the key from this object. (Python cannot guarantee the bytes are
        wiped from RAM, but the vault becomes unusable until reopened.)"""
        self._dek = None
        self._index = {}

    def _require(self, doc_id: str) -> None:
        if doc_id not in self._index:
            raise VaultError(f"No document with id {doc_id}")
