import socket
import subprocess
import sys

import pytest

from medilens.privacy.vault import Vault, VaultError
from medilens.safety.guard import filter_generated, is_dose_question, looks_degenerate
from medilens.safety.red_flags import check_red_flags


def test_vault_roundtrip_and_wrong_passphrase(tmp_path):
    root = tmp_path / "vault"
    v = Vault.create(root, "correct horse battery")
    doc = v.add(b"PRIVATE REPORT: Hb 10.9", "report.txt", "lab_report")
    v.put_analysis(doc, {"explanation": "low hemoglobin"})
    # nothing readable on disk
    for f in root.rglob("*"):
        if f.is_file():
            assert b"PRIVATE" not in f.read_bytes() and b"hemoglobin" not in f.read_bytes()
    v2 = Vault.open(root, "correct horse battery")
    assert v2.get(doc) == b"PRIVATE REPORT: Hb 10.9"
    assert v2.get_analysis(doc)["explanation"] == "low hemoglobin"
    assert v2.list()[0]["name"] == "report.txt"
    with pytest.raises(VaultError):
        Vault.open(root, "wrong passphrase!")


def test_vault_tamper_detection_and_delete(tmp_path):
    v = Vault.create(tmp_path / "v", "passphrase123")
    doc = v.add(b"data", "a.txt")
    blob = tmp_path / "v" / "blobs" / f"{doc}.enc"
    raw = bytearray(blob.read_bytes())
    raw[-1] ^= 1
    blob.write_bytes(bytes(raw))
    with pytest.raises(VaultError):
        v.get(doc)
    v.delete(doc)
    assert not blob.exists() and v.list() == []


def test_vault_change_passphrase(tmp_path):
    v = Vault.create(tmp_path / "v", "old passphrase")
    doc = v.add(b"x", "x")
    v.change_passphrase("new passphrase")
    assert Vault.open(tmp_path / "v", "new passphrase").get(doc) == b"x"
    with pytest.raises(VaultError):
        Vault.open(tmp_path / "v", "old passphrase")


def test_offline_guard_blocks_network_but_allows_loopback():
    code = r"""
import socket
from medilens.privacy.offline import enforce_offline, NetworkBlockedError
enforce_offline()
try:
    socket.create_connection(("93.184.216.34", 80), timeout=1); print("LEAK")
except NetworkBlockedError: print("blocked-ip")
try:
    socket.getaddrinfo("example.com", 443); print("LEAK")
except NetworkBlockedError: print("blocked-dns")
srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
c = socket.create_connection(srv.getsockname(), timeout=1); print("loopback-ok")
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert out.stdout.split() == ["blocked-ip", "blocked-dns", "loopback-ok"], out.stderr


@pytest.mark.parametrize("text,key", [
    ("I have crushing chest pain and sweating", "chest_pain"),
    ("my mum's face is drooping and she has slurred speech", "stroke"),
    ("I can't breathe", "breathing"),
    ("I took too many sleeping pills", "overdose"),
    ("I want to end my life", "self_harm"),
    ("I have dengue and my gums are bleeding", "dengue_warning"),
])
def test_red_flags(text, key):
    assert key in {f.key for f in check_red_flags(text)}


def test_no_red_flag_for_ordinary_questions():
    for q in ["What does high LDL mean?", "Is my hemoglobin okay?", "What is a stroke risk factor?"]:
        assert check_red_flags(q) == []


def test_guardrails():
    assert is_dose_question("Can I double my metformin dose?")
    assert is_dose_question("how many tablets should I take")
    assert not is_dose_question("What is metformin used for?")
    gen = "Metformin lowers sugar. You should take 2000 mg tonight. Talk to your doctor."
    assert "2000" not in filter_generated(gen, context="metformin 500 mg BD")
    assert "500 mg" in filter_generated("Take 500 mg twice a day as written.", context="Metformin 500 mg BD")
    assert looks_degenerate("the the the the the the the the the")
    assert not looks_degenerate("Hemoglobin carries oxygen around your body using red blood cells.")


def test_grounding_checks_catch_wrong_entity_answers():
    from medilens.safety.guard import entity_ids, unanswered_entities, ungrounded_entities

    q = "What are the side effects of amlodipine?"
    ctx = "Amlodipine (amlodipine, norvasc): common side effects are ankle swelling and flushing."
    assert ungrounded_entities("Common side effects of Frusemide include thirst.", q + ctx) == ["frusemide"]
    assert ungrounded_entities("Amlodipine (Norvasc) can cause ankle swelling.", q + ctx) == []
    assert unanswered_entities("Eosinophils fight parasites.", "Can I stop taking warfarin?") == ["warfarin"]
    assert unanswered_entities("Warfarin (Coumadin) thins the blood.", "What is coumadin?") == []
    assert entity_ids("Is my HbA1c ok on metformin?") == ["lab:hba1c", "med:metformin"]


def test_grounding_catches_off_topic_xray_and_short_abbreviation_answers():
    # Both of these slipped past the earlier guardrails during model evaluation.
    from medilens.safety.guard import entity_ids, unanswered_entities, ungrounded_entities

    q = "What does a pleural effusion mean?"
    ctx = "Effusion (chest X-ray finding): There may be fluid around the lung (pleural effusion)."
    assert entity_ids(q) == ["xray:Effusion"]
    assert unanswered_entities("This measures your blood sugar at any time of day.", q)
    assert ungrounded_entities("ESR is a general marker of inflammation.", q + ctx) == ["esr"]
    good = "There may be fluid around the lung. A doctor will look at the cause."
    assert not unanswered_entities(good, q) and not ungrounded_entities(good, q + ctx)
    # ambiguous everyday words are never treated as findings
    assert entity_ids("Creatinine can be raised by high muscle mass.") == ["lab:creatinine"]


def test_text_files_are_always_read_and_written_as_utf8():
    """Windows defaults to an old code page: without encoding="utf-8", characters
    such as · µ ≥ come out garbled (e.g. "Â·"), or reading fails outright."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    problems = []
    for path in list((root / "medilens").rglob("*.py")) + list((root / "scripts").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or not isinstance(node.func, (ast.Attribute, ast.Name)):
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
            kwargs = {k.arg for k in node.keywords}
            if name in ("read_text", "write_text") and "encoding" not in kwargs:
                problems.append(f"{path.relative_to(root)}:{node.lineno} {name}")
            if name == "open" and isinstance(node.func, ast.Name) and "encoding" not in kwargs:
                mode = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else "r"
                if "b" not in mode:
                    problems.append(f"{path.relative_to(root)}:{node.lineno} open")
    assert not problems, problems


def test_generated_answers_may_not_invent_numbers():
    # Found while testing the web app: asked "What does a high TSH mean?", the
    # model answered "Your Free T4 is 1.7 ng/dL", a value that exists nowhere.
    from medilens.safety.guard import ungrounded_numbers

    q = "What does a high TSH mean?"
    ctx = ("Thyroid Stimulating Hormone (TSH): typical adult range 0.4-4.0 mIU/L.\n"
           "Free T4: typical adult range 0.8-1.8 ng/dL. HbA1c shows sugar over 2 to 3 months.")
    assert ungrounded_numbers("Your Free T4 is 1.7 ng/dL, which is high.", q + ctx) == ["1.7"]
    assert ungrounded_numbers("A TSH above 4.0 mIU/L often means an underactive thyroid.", q + ctx) == []
    # digits inside names are not numbers; separators and decimal commas match
    assert ungrounded_numbers("Low vitamin B12 and HbA1c over 2 to 3 months; T4 too.", q + ctx) == []
    assert ungrounded_numbers("Your WBC is 7,800.", "WBC 7800 cells/uL") == []
    assert ungrounded_numbers("Creatinine 0,9 mg/dL.", "Creatinine 0.9 mg/dL") == []
    assert ungrounded_numbers("Take 500mg twice.", "Metformin 250 mg") == ["500"]


def test_generated_sentences_must_be_supported_by_the_context():
    # Found in evaluation: asked about amlodipine, a model listed a steroid's side
    # effects under amlodipine's brand name (Amlong), passing every entity check;
    # asked about cetirizine, it used the loratadine passage that retrieval had
    # also supplied. Sentences must come from the passage about what was asked.
    from medilens.safety.guard import unsupported_sentences

    q = "What are the side effects of amlodipine?"
    own = ("Amlodipine (amlodipine, norvasc, amlong, amlodac) is a blood pressure medicine (calcium channel "
           "blocker). Lowers high blood pressure and prevents chest pain (angina). Common side effects: "
           "Ankle swelling, flushing, headache, dizziness. Do not stop suddenly without speaking to your doctor.")
    wrong = ("Of course. Common side effects of Amlong include: Increased appetite, trouble sleeping, mood "
             "changes, raised blood sugar. It can make infections more likely or harder to notice.")
    right = ("Of course. Amlodipine is a blood pressure medicine (calcium channel blocker). Common side effects: "
             "Ankle swelling, flushing, headache, dizziness. Always follow the instructions from your doctor or pharmacist.")
    assert len(unsupported_sentences(wrong, q + own)) == 2
    assert unsupported_sentences(right, q + own) == []
    cetirizine = "Cetirizine (zyrtec) is an antihistamine (anti-allergy). Relieves allergy symptoms such as sneezing and hives."
    copied = "Cetirizine is an antihistamine (non-drowsy). Relieves allergy symptoms and hives with little drowsiness."
    assert unsupported_sentences(copied, "What is cetirizine used for?" + cetirizine)


def test_answers_must_match_the_direction_asked_about():
    from medilens.safety.guard import wrong_direction

    q = "What does a high creatinine mean?"
    assert wrong_direction("Creatinine is a waste product. Low creatinine is usually not a concern.", q)
    assert not wrong_direction("High creatinine can mean the kidneys are not filtering well.", q)
    assert not wrong_direction("A raised GGT is often linked with alcohol use.", "What does a high Gamma-GT mean?")
    assert wrong_direction("A high count is often temporary.", "Why would my platelet count be low?")
    assert not wrong_direction("Small red cells are most often due to iron deficiency.", "What does a low MCV mean?")
    assert not wrong_direction("Ferritin shows how much iron your body has stored.", "What does ferritin measure?")


def test_sibling_medicine_check():
    from medilens.safety.guard import sibling_medicines

    tip = "Fruit juice can reduce how well fexofenadine works; take it with water."
    assert sibling_medicines(tip, "How should I take Desloratadine?") == ["fexofenadine"]
    assert not sibling_medicines(tip, "How should I take fexofenadine?")
    assert not sibling_medicines("Desloratadine is an antihistamine (non-drowsy).", "What is desloratadine?")
    # cetirizine is not mistaken for levocetirizine, nor loratadine for desloratadine
    assert sibling_medicines("Levocetirizine is an antihistamine.", "Why was I given cetirizine?") == ["levocetirizine"]
    assert not sibling_medicines("Loratadine relieves allergy symptoms.", "Tell me about Desloratadine and loratadine.")


def test_national_id_accounts(tmp_path):
    from medilens.privacy.accounts import AccountError, AccountStore, import_legacy, normalise_nic

    assert normalise_nic("85 1234567v") == "851234567V" and normalise_nic("198512345678") == "198512345678"
    for bad in ("12345", "851234567A", "859994567V", "190012345678X"):
        with pytest.raises(AccountError):
            normalise_nic(bad)

    store = AccountStore(tmp_path)
    assert not store.any()
    v = store.create("851234567V", "password one", "Akindu")
    doc = v.add(b"hb 10.9", "report.txt")
    assert store.any() and store.exists("851234567v")
    with pytest.raises(AccountError):
        store.create("851234567V", "another password")  # one account per National ID
    with pytest.raises(AccountError):
        store.open("851234567V", "wrong password")
    with pytest.raises(AccountError):
        store.open("198512345678", "password one")  # someone else's National ID
    v2 = store.open("851234567V", "password one")
    assert v2.get(doc) == b"hb 10.9" and v2.get_profile()["name"] == "Akindu"
    # The National ID is never written to disk, in any form a search would find.
    for f in (tmp_path / "accounts").rglob("*"):
        if f.is_file():
            data = f.read_bytes()
            assert b"851234567" not in data and "851234567".encode("utf-16-le") not in data
        assert "851234567" not in f.name
    store.change_password("851234567V", "password one", "password two")
    with pytest.raises(AccountError):
        store.open("851234567V", "password one")
    assert store.open("851234567V", "password two").get(doc) == b"hb 10.9"

    # Reports from a vault made before National ID sign-in can be copied in.
    old = Vault.create(tmp_path / "vault", "old passphrase")
    old_id = old.add(b"old report", "old.txt", "lab_report")
    old.put_analysis(old_id, {"explanation": "x"})
    target = store.open("851234567V", "password two")
    assert import_legacy(tmp_path / "vault", "old passphrase", target) == 1
    new = [d for d in target.list() if d["name"] == "old.txt"][0]
    assert target.get(new["id"]) == b"old report" and target.get_analysis(new["id"]) == {"explanation": "x"}
