from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import tempfile
import time
import zipfile
from pathlib import Path

from .models import AnkiDeckNote, AnkiDeckPackage
from .preview import _active_templates_for_note
from .templates import CARD_CSS, OPENL2_CARD_TEMPLATES, OPENL2_NOTE_FIELDS, OPENL2_NOTE_TYPE_NAME


_FIELD_SEP = "\x1f"
_GUID_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _stable_int_id(seed: str) -> int:
    """Derive a deterministic positive integer ID (< 2^50) suitable for Anki SQLite and JS."""
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    value = int.from_bytes(digest[:7], "big") % (1 << 49)
    return value + (1 << 40)


def _stable_guid(note_id: str) -> str:
    """Derive a compact, deterministic Anki GUID from OpenL2NoteId for idempotent re-imports."""
    digest = hashlib.sha256(note_id.encode("utf-8")).digest()
    number = int.from_bytes(digest[:8], "big")
    chars: list[str] = []
    base = len(_GUID_ALPHABET)
    while number > 0:
        number, rem = divmod(number, base)
        chars.append(_GUID_ALPHABET[rem])
    return "".join(chars) or "0"


def _field_checksum(text: str) -> int:
    plain = _HTML_TAG_RE.sub("", text).strip()
    digest = hashlib.sha1(plain.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _init_anki_db(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute(
        "CREATE TABLE col ("
        "id INTEGER PRIMARY KEY, crt INTEGER NOT NULL, mod INTEGER NOT NULL, "
        "scm INTEGER NOT NULL, ver INTEGER NOT NULL, dty INTEGER NOT NULL, "
        "usn INTEGER NOT NULL, ls INTEGER NOT NULL, conf TEXT NOT NULL, "
        "models TEXT NOT NULL, decks TEXT NOT NULL, dconf TEXT NOT NULL, "
        "tags TEXT NOT NULL)"
    )
    cur.execute(
        "CREATE TABLE notes ("
        "id INTEGER PRIMARY KEY, guid TEXT NOT NULL, mid INTEGER NOT NULL, "
        "mod INTEGER NOT NULL, usn INTEGER NOT NULL, tags TEXT NOT NULL, "
        "flds TEXT NOT NULL, sfld TEXT NOT NULL, csum INTEGER NOT NULL, "
        "flags INTEGER NOT NULL, data TEXT NOT NULL)"
    )
    cur.execute(
        "CREATE TABLE cards ("
        "id INTEGER PRIMARY KEY, nid INTEGER NOT NULL, did INTEGER NOT NULL, "
        "ord INTEGER NOT NULL, mod INTEGER NOT NULL, usn INTEGER NOT NULL, "
        "type INTEGER NOT NULL, queue INTEGER NOT NULL, due INTEGER NOT NULL, "
        "ivl INTEGER NOT NULL, factor INTEGER NOT NULL, reps INTEGER NOT NULL, "
        "lapses INTEGER NOT NULL, left INTEGER NOT NULL, odue INTEGER NOT NULL, "
        "odid INTEGER NOT NULL, flags INTEGER NOT NULL, data TEXT NOT NULL)"
    )
    cur.execute(
        "CREATE TABLE revlog ("
        "id INTEGER PRIMARY KEY, cid INTEGER NOT NULL, usn INTEGER NOT NULL, "
        "ease INTEGER NOT NULL, ivl INTEGER NOT NULL, lastIvl INTEGER NOT NULL, "
        "factor INTEGER NOT NULL, time INTEGER NOT NULL, type INTEGER NOT NULL)"
    )
    cur.execute(
        "CREATE TABLE graves ("
        "usn INTEGER NOT NULL, oid INTEGER NOT NULL, type INTEGER NOT NULL)"
    )
    cur.execute("CREATE INDEX ix_notes_usn ON notes (usn)")
    cur.execute("CREATE INDEX ix_cards_usn ON cards (usn)")
    cur.execute("CREATE INDEX ix_revlog_usn ON revlog (usn)")
    cur.execute("CREATE INDEX ix_cards_nid ON cards (nid)")
    cur.execute("CREATE INDEX ix_cards_sched ON cards (did, queue, due)")
    cur.execute("CREATE INDEX ix_revlog_cid ON revlog (cid)")
    cur.execute("CREATE INDEX ix_notes_csum ON notes (csum)")


def _build_model_json(model_id: int, now_sec: int) -> dict[str, object]:
    fields = [
        {
            "name": name,
            "ord": idx,
            "sticky": False,
            "rtl": False,
            "font": "Arial",
            "size": 18,
            "media": [],
        }
        for idx, name in enumerate(OPENL2_NOTE_FIELDS)
    ]
    templates = [
        {
            "name": tmpl.name,
            "ord": idx,
            "qfmt": tmpl.qfmt,
            "afmt": tmpl.afmt,
            "bqfmt": "",
            "bafmt": "",
            "did": None,
            "bfont": "",
            "bsize": 0,
        }
        for idx, tmpl in enumerate(OPENL2_CARD_TEMPLATES)
    ]
    return {
        str(model_id): {
            "id": model_id,
            "name": OPENL2_NOTE_TYPE_NAME,
            "type": 0,
            "mod": now_sec,
            "usn": -1,
            "sortf": 1,  # Sort by Target field
            "did": None,
            "tmpls": templates,
            "flds": fields,
            "css": CARD_CSS,
            "latexPre": "",
            "latexPost": "",
            "latexsvg": False,
            "req": [[idx, "any", [idx]] for idx in range(len(templates))],
        }
    }


def _build_decks_json(deck_ids: dict[str, int], now_sec: int) -> dict[str, object]:
    decks: dict[str, object] = {
        "1": {
            "id": 1,
            "mod": now_sec,
            "name": "Default",
            "usn": 0,
            "lrnToday": [0, 0],
            "revToday": [0, 0],
            "newToday": [0, 0],
            "timeToday": [0, 0],
            "collapsed": False,
            "browserCollapsed": False,
            "desc": "",
            "dyn": 0,
            "conf": 1,
            "extendNew": 0,
            "extendRev": 0,
        }
    }
    for name, deck_id in deck_ids.items():
        decks[str(deck_id)] = {
            "id": deck_id,
            "mod": now_sec,
            "name": name,
            "usn": -1,
            "lrnToday": [0, 0],
            "revToday": [0, 0],
            "newToday": [0, 0],
            "timeToday": [0, 0],
            "collapsed": False,
            "browserCollapsed": False,
            "desc": "",
            "dyn": 0,
            "conf": 1,
            "extendNew": 0,
            "extendRev": 0,
        }
    return decks


def _default_dconf(now_sec: int) -> dict[str, object]:
    return {
        "1": {
            "id": 1,
            "mod": now_sec,
            "name": "Default",
            "usn": 0,
            "maxTaken": 60,
            "autoplay": True,
            "timer": 0,
            "replayq": True,
            "new": {
                "bury": True,
                "delays": [1, 10],
                "initialFactor": 2500,
                "ints": [1, 4, 7],
                "order": 1,
                "perDay": 20,
            },
            "rev": {
                "bury": True,
                "ease4": 1.3,
                "fuzz": 0.05,
                "ivlFct": 1,
                "maxIvl": 36500,
                "perDay": 200,
            },
            "lapse": {
                "delays": [10],
                "leechAction": 0,
                "leechFails": 8,
                "minInt": 1,
                "mult": 0,
            },
        }
    }


def _default_col_conf(active_deck_id: int) -> dict[str, object]:
    return {
        "activeDecks": [active_deck_id],
        "curDeck": active_deck_id,
        "newSpread": 0,
        "collapseTime": 1200,
        "timeLim": 0,
        "estTimes": True,
        "dueCounts": True,
        "curModel": None,
        "nextPos": 1,
        "sortType": "noteFld",
        "sortBackwards": False,
        "addToCur": True,
    }


def _template_ordinals(note: AnkiDeckNote, *, enabled_card_types: tuple[str, ...] | None = None) -> list[int]:
    active_names = {
        tmpl.name for tmpl in _active_templates_for_note(note, enabled_card_types=enabled_card_types)
    }
    return [idx for idx, tmpl in enumerate(OPENL2_CARD_TEMPLATES) if tmpl.name in active_names]


def write_apkg(package: AnkiDeckPackage, output_path: Path, *, timestamp_sec: int | None = None) -> Path:
    """Build a self-contained Anki .apkg archive with note types, subdecks, cards, and media."""
    now_sec = int(time.time()) if timestamp_sec is None else timestamp_sec
    now_ms = now_sec * 1000
    model_id = _stable_int_id(f"openl2:model:{OPENL2_NOTE_TYPE_NAME}")

    deck_names = sorted({package.root_deck_name, *(note.deck_name for note in package.notes)})
    deck_ids = {name: _stable_int_id(f"openl2:deck:{name}") for name in deck_names}
    root_deck_id = deck_ids[package.root_deck_name]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "collection.anki2"
        conn = sqlite3.connect(db_path)
        try:
            _init_anki_db(conn)
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO col VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    1,
                    now_sec,
                    now_ms,
                    now_ms,
                    11,
                    0,
                    0,
                    0,
                    json.dumps(_default_col_conf(root_deck_id)),
                    json.dumps(_build_model_json(model_id, now_sec)),
                    json.dumps(_build_decks_json(deck_ids, now_sec)),
                    json.dumps(_default_dconf(now_sec)),
                    "{}",
                ),
            )

            due_counter = 1
            used_note_ids: set[int] = set()
            used_card_ids: set[int] = set()

            for note in package.notes:
                nid = _stable_int_id(f"openl2:nid:{note.note_id}")
                while nid in used_note_ids:
                    nid += 1
                used_note_ids.add(nid)

                fields = note.fields_dict()
                ordered_values = [fields[name] for name in OPENL2_NOTE_FIELDS]
                flds_blob = _FIELD_SEP.join(ordered_values)
                sfld = fields["Target"] or fields["OpenL2NoteId"]
                tags_blob = f" {' '.join(note.tags)} " if note.tags else ""

                cur.execute(
                    "INSERT INTO notes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        nid,
                        _stable_guid(note.note_id),
                        model_id,
                        now_sec,
                        -1,
                        tags_blob,
                        flds_blob,
                        sfld,
                        _field_checksum(sfld),
                        0,
                        "",
                    ),
                )

                deck_id = deck_ids[note.deck_name]
                for ord_idx in _template_ordinals(note, enabled_card_types=package.enabled_card_types):
                    cid = _stable_int_id(f"openl2:cid:{note.note_id}:{ord_idx}")
                    while cid in used_card_ids:
                        cid += 1
                    used_card_ids.add(cid)
                    cur.execute(
                        "INSERT INTO cards VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            cid,
                            nid,
                            deck_id,
                            ord_idx,
                            now_sec,
                            -1,
                            0,  # new
                            0,  # new queue
                            due_counter,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            "",
                        ),
                    )
                    due_counter += 1

            conn.commit()
        finally:
            conn.close()

        media_map: dict[str, str] = {}
        media_files: list[tuple[str, Path]] = []
        seen_filenames: set[str] = set()
        for asset in package.media_assets:
            if asset.filename in seen_filenames or not asset.path.is_file():
                continue
            seen_filenames.add(asset.filename)
            idx_key = str(len(media_files))
            media_map[idx_key] = asset.filename
            media_files.append((idx_key, asset.path))

        with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(db_path, arcname="collection.anki2")
            zf.writestr("media", json.dumps(media_map, ensure_ascii=False))
            for idx_key, media_path in media_files:
                zf.write(media_path, arcname=idx_key)

    return output_path
