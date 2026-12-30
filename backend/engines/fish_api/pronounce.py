"""The app's pronunciation dictionary (Settings -> Pronunciation) as Fish's own ``pronunciation_dictionary`` request field.

CMU entries become ``phoneme`` rules, respellings ``alias`` rules, and IPA entries ``phoneme`` rules on drama-3 (the only Fish model
that reads IPA). Fish matches keys as plain substrings, with no idea of a word or of a ``[direction]``: a rule for "cat" would also
rewrite "category". So the rules are only sent when Fish would hit exactly the whole words we mean; otherwise the same replacements are
written into the text (phonemes between Fish's phoneme markers), which speaks the same.
"""
from __future__ import annotations

import re
from typing import Optional

from services import pronunciation as lexicon

_P_START, _P_END = "<|phoneme_start|>", "<|phoneme_end|>"
#: Never touched by the dictionary: an inline [[override]], markers, Fish's [directions] and <paired> word tags.
_PROTECTED = re.compile(
    r"\[\[[^\[\]]{0,256}\]\]"
    r"|<\|phoneme_start\|>[^<\n]{0,1024}<\|phoneme_end\|>"
    r"|<\|[^<>|\n]{1,64}\|>"
    r"|\[[^\[\]\n]{1,400}\]"
    r"|</?[A-Za-z]{1,20}>")
_ALIAS_KEY_BAD = re.compile(r"[<>()\[\]\x00-\x1f\x7f]")


def rules_for(entries, language: Optional[str], model: str) -> tuple[dict[str, dict], list[str]]:
    """``(term -> {"value", "type"}, terms this model cannot use)``: enabled entries for this language, a language entry beating a global one."""
    matches = lexicon._scope_matcher(language)
    everywhere: dict[str, dict] = {}
    scoped: dict[str, dict] = {}
    unsupported: list[str] = []
    for e in entries or []:
        term = (e["term"] or "").strip()
        if not term or not int(e["enabled"] or 0):
            continue
        scope = (e["language"] or "*").strip() or "*"
        if scope != "*" and not (matches and matches(scope)):
            continue
        kind = (e["type"] or "respelling").strip().lower()
        value = str(e["replacement"] or "")
        if kind == "cmu":
            rule = {"value": " ".join(value.upper().split()), "type": "phoneme"}
        elif kind == "ipa":
            if not model.startswith("drama-3"):
                unsupported.append(term)
                continue
            rule = {"value": value.strip().strip("/"), "type": "phoneme"}
        else:
            rule = {"value": value, "type": "alias"}
        target = everywhere if scope == "*" else scoped
        target.pop(term, None)  # a later entry wins, also against a case variant of the same length
        target[term] = rule
    # A language entry replaces the global one even when they are spelled with different capitals.
    folded = {term.lower() for term in scoped}
    merged = {term: rule for term, rule in everywhere.items() if term.lower() not in folded}
    return {**merged, **scoped}, unsupported


def _sendable(key: str, rule: dict) -> bool:
    """Within the limits of one Fish rule (a longer or odd one is written into the text instead)."""
    value = rule["value"]
    if not 1 <= len(key) <= 256 or not 1 <= len(value) <= 1024 or not value.strip():
        return False
    if _P_START in key + value or _P_END in key + value:
        return False
    return rule["type"] != "alias" or not (_ALIAS_KEY_BAD.search(key) or "<|" in value or "|>" in value)


def apply(text: str, entries, language: Optional[str], model: str, *, native: bool = True) -> tuple[str, Optional[list], list[str]]:
    """``(text to send, pronunciation_dictionary or None, notes for Preview)``. ``native=False`` always writes into the text."""
    rules, unsupported = rules_for(entries, language, model)
    keys = list(rules)
    pattern, lookup = lexicon._compile({k: k for k in keys})

    plain, written, wanted, used = [], [], [], {}
    position = 0  # in the plain text Fish would match against

    def keep(piece: str) -> None:
        nonlocal position
        plain.append(piece)
        written.append(piece)
        position += len(piece)

    def speak(piece: str) -> None:
        nonlocal position
        last = 0
        for m in (pattern.finditer(piece) if pattern else ()):
            key = lookup[m.lastgroup]
            rule = rules[key]
            used[key] = rule
            wanted.append((position + m.start(), position + m.end(), key))
            value = rule["value"]
            written.append(piece[last:m.start()])
            written.append(f"{_P_START}{value}{_P_END}" if rule["type"] == "phoneme" else value)
            last = m.end()
        written.append(piece[last:])
        plain.append(piece)
        position += len(piece)

    end = 0
    for m in _PROTECTED.finditer(text):
        speak(text[end:m.start()])
        keep(lexicon.apply_inline_overrides(m.group(0)))
        end = m.end()
    speak(text[end:])

    notes = []
    spoken = _PROTECTED.sub(" ", text)
    missed = [t for t in dict.fromkeys(unsupported) if lexicon.apply_lexicon(spoken, {t: "\0"}) != spoken]
    if missed:
        notes.append(f"IPA pronunciations only work on drama-3, so they are not used here: {', '.join(missed)}. Use a CMU entry instead.")
    if not used:
        return "".join(plain), None, notes
    if native and all(_sendable(k, r) for k, r in used.items()) and _fish_matches("".join(plain), list(used)) == wanted:
        items = [{"key": k, "value": r["value"], "type": r["type"], "case_sensitive": False} for k, r in used.items()]
        return "".join(plain), [{"items": items}], notes
    return "".join(written), None, notes


def _fish_matches(text: str, keys: list[str]) -> list[tuple[int, int, str]]:
    """Where Fish itself would apply these keys: plain substrings, ASCII case-folding, earliest then longest."""
    ordered = sorted(keys, key=len, reverse=True)
    naive = re.compile("|".join(f"({re.escape(k)})" for k in ordered), re.IGNORECASE | re.ASCII)
    return [(m.start(), m.end(), ordered[m.lastindex - 1]) for m in naive.finditer(text)]


def for_request(text: str, language: Optional[str], model: str, *, native: bool = True) -> tuple[str, Optional[list], list[str]]:
    """``apply`` with the saved dictionary. Switched off or unreadable = no entries (inline overrides still work), never a failed render."""
    rows = []
    if lexicon.enabled():
        try:
            rows = lexicon.load_entries_from_db()
        except Exception:  # noqa: BLE001 - table missing or database busy
            rows = []
    return apply(text, rows, language, model, native=native)


__all__ = ["apply", "for_request", "rules_for"]
