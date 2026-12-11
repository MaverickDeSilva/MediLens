"""Sign-in with a National ID and a password. Each person gets their own vault.

* The National ID is personal data, so it is never written to disk. A vault's
  folder is named by a slow, salted hash of it (scrypt with a random salt kept
  on this computer), so the folder name does not reveal the ID.
* The National ID and the password together are the secret from which the
  vault's key-encryption key is derived (see vault.py). Neither is stored, and
  a forgotten password cannot be recovered.

Sri Lankan National Identity Card numbers are accepted in both formats: the
old one (9 digits and V or X, e.g. 851234567V) and the new one (12 digits,
e.g. 198512345678).
"""

from __future__ import annotations

import os
import re
import secrets
from pathlib import Path

from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from .vault import Vault, VaultError

MIN_PASSWORD = 8
_OLD_NIC = re.compile(r"\d{9}[VX]")
_NEW_NIC = re.compile(r"(19|20)\d{10}")


class AccountError(VaultError):
    pass


def normalise_nic(nic: str) -> str:
    """Upper-case, without spaces or dashes; raises AccountError if it is not a
    valid National ID. The day-of-year digits are checked too (001-366, or
    501-866 for women), which catches most typing mistakes."""
    n = re.sub(r"[\s-]", "", str(nic or "")).upper()
    if _OLD_NIC.fullmatch(n):
        day = int(n[2:5])
    elif _NEW_NIC.fullmatch(n):
        day = int(n[4:7])
    else:
        raise AccountError("Enter a valid National ID: 9 digits and V or X (e.g. 851234567V), or 12 digits (e.g. 198512345678).")
    if not (1 <= day <= 366 or 501 <= day <= 866):
        raise AccountError("This National ID number is not valid. Please check it.")
    return n


def _secret(nic: str, password: str) -> str:
    return f"medilens-nic:{nic}\n{password}"


class AccountStore:
    def __init__(self, home: Path):
        self.root = Path(home) / "accounts"

    def _salt(self) -> bytes:
        p = self.root / "salt"
        if not p.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            os.chmod(self.root, 0o700)
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(secrets.token_bytes(16))
        return p.read_bytes()

    def vault_dir(self, nic: str) -> Path:
        n = normalise_nic(nic)
        tag = Scrypt(salt=self._salt(), length=16, n=2**14, r=8, p=1).derive(n.encode())
        return self.root / tag.hex()

    def any(self) -> bool:
        return self.root.exists() and any(Vault.exists(p) for p in self.root.iterdir() if p.is_dir())

    def exists(self, nic: str) -> bool:
        return Vault.exists(self.vault_dir(nic))

    def create(self, nic: str, password: str, name: str = "") -> Vault:
        n = normalise_nic(nic)
        if len(password) < MIN_PASSWORD:
            raise AccountError(f"Use a password of at least {MIN_PASSWORD} characters.")
        root = self.vault_dir(n)
        if Vault.exists(root):
            raise AccountError("An account with this National ID already exists on this computer. Sign in instead.")
        v = Vault.create(root, _secret(n, password))
        v.put_profile({"name": " ".join(str(name).split())[:60]})
        return v

    def open(self, nic: str, password: str) -> Vault:
        root = self.vault_dir(nic)
        if not Vault.exists(root):
            raise AccountError("No account with this National ID on this computer. Create one first.")
        try:
            return Vault.open(root, _secret(normalise_nic(nic), password))
        except VaultError:
            raise AccountError("The National ID or password is incorrect.") from None

    def change_password(self, nic: str, current: str, new: str) -> Vault:
        """Checks the current password, then re-wraps the vault key with the new one."""
        if len(new) < MIN_PASSWORD:
            raise AccountError(f"Use a password of at least {MIN_PASSWORD} characters.")
        v = self.open(nic, current)
        v.change_passphrase(_secret(normalise_nic(nic), new))
        return v


def import_legacy(legacy_root: Path, passphrase: str, target: Vault) -> int:
    """Copy the documents of a vault from before National ID sign-in (opened
    with a passphrase) into a signed-in account. The old vault is left as it is."""
    old = Vault.open(legacy_root, passphrase)
    n = 0
    for d in reversed(old.list()):
        new_id = target.add(old.get(d["id"]), d["name"], d["kind"], d.get("meta"))
        a = old.get_analysis(d["id"])
        if a is not None:
            target.put_analysis(new_id, a)
        n += 1
    old.lock()
    return n
