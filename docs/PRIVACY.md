# Privacy and threat model

Medical documents are among the most sensitive data a person has. MediLens is designed so that **no one except the user can access them**, including the developers.

## Guarantees provided by the code

| Protection | Implementation |
|---|---|
| **No data leaves the device** | All models run locally. `privacy/offline.py` patches the socket layer at startup (CLI and web app) so any connection or DNS lookup to a non-loopback address raises an error. There is no telemetry, analytics, update check or crash reporting. |
| **Encrypted at rest** | `privacy/vault.py`: documents, analyses and the document index are encrypted with AES-256-GCM using a random data key. That key is wrapped with a key derived from your National ID and password together by scrypt (N=2¹⁵, r=8, p=1). File names on disk are random IDs; even the list of documents and your name are encrypted. |
| **One vault per person** | `privacy/accounts.py`: each National ID has its own vault. The folder is named by a salted scrypt hash of the ID (the salt is random per computer), so the folder name does not reveal the ID. |
| **Tamper detection** | GCM authentication plus each blob's ID bound as associated data: modified, truncated or swapped files are rejected. |
| **National ID and password never stored** | Only the wrapped key, the KDF salts and the hashed folder name are written. A forgotten password means the data is unrecoverable, by design. |
| **Owner-only files** | The vault directory is created `0700` and files `0600` (on POSIX systems). |
| **Deletion** | Files are overwritten with random bytes before removal (best effort; see limits below). |
| **Local web UI is not a network service** | Binds to `127.0.0.1` only; a random per-launch token is required on every API call (other websites in your browser cannot use it); the `Host` header is checked (blocks DNS rebinding); a strict Content-Security-Policy stops the page loading or sending anything to another origin; request contents are never logged. |
| **No personal data in the repo** | `.gitignore` excludes data, checkpoints and vault folders. |

## What MediLens cannot protect against

- **A compromised computer.** Malware, keyloggers or someone with administrator access can read what you see and type. Keep your OS updated.
- **A signed-in session.** While you are signed in, anyone using your computer can view your reports. Sign out (More > Sign out, or Ctrl+C on the server) when you're done.
- **Guessing a National ID.** A National ID is not secret to people who know you, so the password is what protects your reports: choose one others cannot guess.
- **Copies outside the vault.** The original photo in your camera roll or Downloads folder, exported files, and screenshots are not encrypted by MediLens. Delete them after importing.
- **Memory and swap.** Decrypted data exists in RAM while in use and could be written to swap or hibernation files. Use full-disk encryption (BitLocker, FileVault, LUKS) for complete coverage.
- **SSD remnants.** Overwrite-before-delete is not guaranteed on SSDs, but leftover blocks are ciphertext and useless without the key.
- **Code outside Python's socket layer.** The offline guard covers this Python process. For a hard guarantee, also add an OS firewall rule blocking the Python executable from the network.

## Recommendations for users
1. Use a long password (for example four or more random words).
2. Enable full-disk encryption on your device.
3. Sign out when finished; delete original files you've imported.
4. Back up the accounts folder (`~/.medilens/accounts`). It's encrypted, so backups are safe, but you need your National ID and password to restore.
5. Reports saved by versions before 0.5 (one vault opened with a passphrase, `~/.medilens/vault`) can be copied into your account: More > Import from an older vault.

## Training data privacy (for developers)
- Never train on other people's documents without informed consent and de-identification.
- A model fine-tuned on personal documents can memorise them. Such checkpoints must stay on that person's device and must never be shared.
- The default training pipeline uses only public datasets and synthetic data.
