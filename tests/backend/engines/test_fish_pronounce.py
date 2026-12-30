"""The app's pronunciation dictionary as Fish's ``pronunciation_dictionary``: what is sent, and what must never be rewritten."""
from __future__ import annotations

import pytest

from engines.fish_api import pronounce, story, story_jobs


def _e(term, replacement, type="respelling", language="*", enabled=1):
    return {"term": term, "replacement": replacement, "type": type, "language": language, "enabled": enabled}


NEPHIS = _e("Nephis", "n eh1 f ih0 s", "cmu")
START, END = "<|phoneme_start|>", "<|phoneme_end|>"


def _items(dictionary):
    return [(i["key"], i["value"], i["type"]) for i in dictionary[0]["items"]]


def test_cmu_is_a_phoneme_rule_and_a_respelling_an_alias_and_the_text_stays_as_written():
    text, sent, notes = pronounce.apply("[calm] Nephis read SQL.", [NEPHIS, _e("SQL", "sequel"), _e("unused", "x")], None, "s3-pro")
    assert text == "[calm] Nephis read SQL." and notes == []
    assert _items(sent) == [("Nephis", "N EH1 F IH0 S", "phoneme"), ("SQL", "sequel", "alias")]


def test_nothing_is_added_when_no_term_is_spoken():
    assert pronounce.apply("Hello.", [NEPHIS], None, "s3-pro") == ("Hello.", None, [])


@pytest.mark.parametrize("text,expected", [
    ("A cat in a category.", "A kitty in a category."),  # Fish would match the substring too
    ("[cat voice] The cat.", "[cat voice] The kitty."),  # a direction is never rewritten
    ("<|speaker:0|>The cat, concatenated.", "<|speaker:0|>The kitty, concatenated."),
])
def test_rules_are_written_into_the_text_when_fish_would_hit_more_than_the_word(text, expected):
    assert pronounce.apply(text, [_e("cat", "kitty")], None, "s3-pro") == (expected, None, [])


def test_a_term_only_found_in_a_direction_changes_nothing():
    assert pronounce.apply("[soft] Hello.", [_e("soft", "loud")], None, "s3-pro") == ("[soft] Hello.", None, [])


def test_the_basics_only_form_uses_phoneme_markers():
    text, sent, _ = pronounce.apply("Nephis!", [NEPHIS], None, "s3-pro", native=False)
    assert text == f"{START}N EH1 F IH0 S{END}!" and sent is None


def test_ipa_is_sent_to_drama_3_only_and_the_skip_is_reported():
    ipa = _e("Kubernetes", "/kuːbərˈnɛtiːz/", "ipa")
    assert _items(pronounce.apply("Kubernetes.", [ipa], None, "drama-3")[1]) == [("Kubernetes", "kuːbərˈnɛtiːz", "phoneme")]
    text, sent, notes = pronounce.apply("Kubernetes.", [ipa], None, "s3-pro-free")
    assert text == "Kubernetes." and sent is None and "Kubernetes" in notes[0]
    assert pronounce.apply("Hello.", [ipa], None, "s3-pro")[2] == []


def test_inline_override_wins_and_empty_or_odd_entries_are_written_into_the_text():
    text, sent, _ = pronounce.apply("[[SQL|squeal]] and SQL", [_e("SQL", "sequel")], None, "s3-pro")
    assert text == "squeal and SQL" and _items(sent) == [("SQL", "sequel", "alias")]
    assert pronounce.apply("[[SQL]] and SQL", [_e("SQL", "sequel")], None, "s3-pro")[:2] == ("SQL and sequel", None)
    assert pronounce.apply("No um here", [_e("um", "")], None, "s3-pro")[:2] == ("No  here", None)  # Fish rejects an empty value
    assert pronounce.apply("a (tm) b", [_e("(tm)", "trademark")], None, "s3-pro")[:2] == ("a trademark b", None)


def test_language_scope_and_disabled_entries():
    rows = [_e("Nephis", "global"), _e("nephis", "english", language="en"), _e("Sunny", "x", enabled=0)]
    assert _items(pronounce.apply("Nephis, Sunny", rows, "en", "s3-pro")[1]) == [("nephis", "english", "alias")]
    assert _items(pronounce.apply("Nephis, Sunny", rows, None, "s3-pro")[1]) == [("Nephis", "global", "alias")]


def test_the_longest_term_wins():
    rows = [_e("Dr", "Doctor"), _e("Dr. Smith", "Doc Smythe")]
    assert _items(pronounce.apply("Dr. Smith", rows, None, "s3-pro")[1]) == [("Dr. Smith", "Doc Smythe", "alias")]


def test_a_render_request_carries_the_dictionary_and_passes_the_schema(monkeypatch):
    monkeypatch.setattr("services.settings_store.get_text", lambda k: None)
    monkeypatch.delenv("FISH_TTS_MODEL", raising=False)
    monkeypatch.setattr("services.pronunciation.load_entries_from_db", lambda: [NEPHIS])
    draft = story.Draft(title="P", cast={"Shadow": "vsh"},
                        chunks=[story.Chunk(id="a", text="Nephis smiled."), story.Chunk(id="b", text="Who?", speaker="Shadow")],
                        settings=story.StorySettings(default_voice="vnar"))
    shown = story_jobs.preview(draft)
    first, second = (r["body"] for r in shown["requests"])
    assert shown["requests"][0]["model"] == "s3-pro-free"  # the default model
    assert shown["invalid"] == 0 and _items(first["pronunciation_dictionary"]) == [("Nephis", "N EH1 F IH0 S", "phoneme")]
    assert "pronunciation_dictionary" not in second
    draft.settings.request_mode = "multi"
    both = story_jobs.preview(draft)["requests"]
    assert len(both) == 1 and both[0]["body"]["pronunciation_dictionary"] and "Nephis" in both[0]["body"]["text"]
    draft.settings.minimal_request = True
    basics = story_jobs.preview(draft)["requests"][0]["body"]
    assert set(basics) == set(story_jobs.MINIMAL_FIELDS) and START in basics["text"]
    assert story.check_request({**first, "pronunciation_dictionary": [{"items": [{"key": "", "value": "x"}]}]})
