from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .models import AnkiDeckPackage
from .templates import CARD_CSS, OPENL2_CARD_TEMPLATES, OPENL2_NOTE_FIELDS, OPENL2_NOTE_TYPE_NAME


DEFAULT_ANKICONNECT_URL = "http://127.0.0.1:8765"


@dataclass(frozen=True)
class AnkiSyncSummary:
    decks_created: int
    model_created: bool
    media_uploaded: int
    notes_added: int
    notes_updated: int
    dry_run: bool = False


class AnkiConnectClient:
    """Minimal stdlib HTTP client for AnkiConnect (default http://127.0.0.1:8765)."""

    def __init__(self, url: str = DEFAULT_ANKICONNECT_URL, *, timeout: float = 15.0) -> None:
        self.url = url
        self.timeout = timeout

    def invoke(self, action: str, **params: Any) -> Any:
        payload = json.dumps({"action": action, "version": 6, "params": params}).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Could not reach AnkiConnect at {self.url}. Make sure Anki Desktop is running with AnkiConnect installed."
            ) from error
        if not isinstance(body, dict) or "error" not in body or "result" not in body:
            raise RuntimeError(f"Unexpected AnkiConnect response for action {action!r}: {body!r}")
        if body["error"] is not None:
            raise RuntimeError(f"AnkiConnect error in {action!r}: {body['error']}")
        return body["result"]


def sync_package_to_ankiconnect(
    package: AnkiDeckPackage,
    *,
    client: AnkiConnectClient | None = None,
    url: str = DEFAULT_ANKICONNECT_URL,
    dry_run: bool = False,
) -> AnkiSyncSummary:
    """Idempotently sync decks, note type, media, and notes to Anki via AnkiConnect."""
    active_client = client or AnkiConnectClient(url=url)
    deck_names = sorted({package.root_deck_name, *(note.deck_name for note in package.notes)})

    if dry_run:
        return AnkiSyncSummary(
            decks_created=len(deck_names),
            model_created=False,
            media_uploaded=len(package.media_assets),
            notes_added=len(package.notes),
            notes_updated=0,
            dry_run=True,
        )

    existing_decks = set(active_client.invoke("deckNames") or [])
    decks_created = 0
    for deck_name in deck_names:
        if deck_name not in existing_decks:
            active_client.invoke("createDeck", deck=deck_name)
            decks_created += 1

    existing_models = set(active_client.invoke("modelNames") or [])
    model_created = False
    card_templates = [
        {"Name": tmpl.name, "Front": tmpl.qfmt, "Back": tmpl.afmt}
        for tmpl in OPENL2_CARD_TEMPLATES
    ]
    if OPENL2_NOTE_TYPE_NAME not in existing_models:
        active_client.invoke(
            "createModel",
            modelName=OPENL2_NOTE_TYPE_NAME,
            inOrderFields=list(OPENL2_NOTE_FIELDS),
            css=CARD_CSS,
            cardTemplates=card_templates,
        )
        model_created = True
    else:
        active_client.invoke(
            "updateModelTemplates",
            model={
                "name": OPENL2_NOTE_TYPE_NAME,
                "templates": {
                    tmpl.name: {"Front": tmpl.qfmt, "Back": tmpl.afmt}
                    for tmpl in OPENL2_CARD_TEMPLATES
                },
            },
        )
        active_client.invoke(
            "updateModelStyling",
            model={"name": OPENL2_NOTE_TYPE_NAME, "css": CARD_CSS},
        )

    media_uploaded = 0
    seen_media: set[str] = set()
    for asset in package.media_assets:
        if asset.filename in seen_media or not asset.path.is_file():
            continue
        seen_media.add(asset.filename)
        encoded = base64.b64encode(asset.path.read_bytes()).decode("ascii")
        active_client.invoke("storeMediaFile", filename=asset.filename, data=encoded)
        media_uploaded += 1

    notes_added = 0
    notes_updated = 0
    for note in package.notes:
        query = f'note:"{OPENL2_NOTE_TYPE_NAME}" "OpenL2NoteId:{note.note_id}"'
        existing_ids = active_client.invoke("findNotes", query=query) or []
        fields = note.fields_dict()
        if existing_ids:
            anki_note_id = existing_ids[0]
            active_client.invoke("updateNoteFields", note={"id": anki_note_id, "fields": fields})
            notes_updated += 1
        else:
            active_client.invoke(
                "addNote",
                note={
                    "deckName": note.deck_name,
                    "modelName": OPENL2_NOTE_TYPE_NAME,
                    "fields": fields,
                    "tags": list(note.tags),
                    "options": {"allowDuplicate": False},
                },
            )
            notes_added += 1

    return AnkiSyncSummary(
        decks_created=decks_created,
        model_created=model_created,
        media_uploaded=media_uploaded,
        notes_added=notes_added,
        notes_updated=notes_updated,
        dry_run=False,
    )
