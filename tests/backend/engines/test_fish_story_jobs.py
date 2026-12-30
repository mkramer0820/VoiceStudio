"""Fish story jobs: organized output, durable records, request log, resume. Fish is stubbed."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time

import numpy as np
import pytest
import soundfile as sf

from engines.fish_api import client, story, story_jobs


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    for name in ("FISH_API_KEY", "FISH_TTS_FORMAT", "FISH_TTS_MAX_CONCURRENCY", "FISH_TTS_REFERENCE_ID",
                 "FISH_STORY_OUTPUT_DIR", "FISH_TTS_SAMPLE_RATE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FISH_API_KEY", "sk-super-secret-key-123456")
    monkeypatch.setattr("services.settings_store.get_text", lambda k: None)
    monkeypatch.setattr(story, "_store_dir", lambda: str(tmp_path / "drafts"))
    os.makedirs(tmp_path / "drafts", exist_ok=True)
    monkeypatch.setattr("core.config.DATA_DIR", str(tmp_path / "data"), raising=False)
    yield tmp_path
    story_jobs._jobs.clear()  # other test modules list jobs; leave none behind


def _wav(rate=44100, seconds=0.2) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(rate * seconds), dtype="float32"), rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _draft(title="The Long Night", **settings) -> story.Draft:
    return story.Draft(
        title=title,
        chunks=[
            story.Chunk(id="a", text="Hello there.", speaker="Shadow", voice="vsh"),
            story.Chunk(id="b", text="He looked around.", voice=None),
            story.Chunk(id="c", text="Run!", speaker="Snuggle", voice="vsn"),
        ],
        voices={"vsh": "sun_2", "vsn": "sniggle", "vnar": "Narrator"},
        settings=story.StorySettings(**{"request_mode": "single", "default_voice": "vnar", **settings}),
    )


def _wait(job_id, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        job = story_jobs.get_job(job_id)
        if job and job["status"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError("render did not finish")


def _ok(monkeypatch, rate=44100):
    def fake(body, *, meta=None, **_):
        if meta is not None:
            meta.update(attempts=1, elapsed_ms=12, status=200, content_type="audio/wav")
        return _wav(rate)

    monkeypatch.setattr(client, "synthesize", fake)


def _read_lines(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_run_folder_is_organised_by_story_and_run(monkeypatch):
    _ok(monkeypatch)
    job = _wait(story_jobs.start_render(_draft(), draft_id="abc123def")["id"])
    run = job["out_dir"]
    story_folder = os.path.basename(os.path.dirname(run))
    assert story_folder == "the-long-night"
    assert re.match(rf"^run-001_\d{{8}}-\d{{6}}_{job['id']}$", os.path.basename(run))
    assert os.path.dirname(os.path.dirname(run)) == story_jobs.default_output_root()
    names = sorted(os.listdir(run))
    for expected in ("job.json", "story.json", "settings.json", "requests.jsonl", "run.log",
                     "manifest.json", "story.wav"):
        assert expected in names
    audio = [n for n in names if n.endswith(".wav") and n != "story.wav"]
    assert audio == ["001_Shadow_sun_2.wav", "002_narration_Narrator.wav", "003_Snuggle_sniggle.wav"]


def test_a_renamed_draft_keeps_using_its_own_folder(monkeypatch):
    _ok(monkeypatch)
    first = _wait(story_jobs.start_render(_draft("First name"), draft_id="zzz999")["id"])
    second = _wait(story_jobs.start_render(_draft("Totally different"), draft_id="zzz999")["id"])
    assert os.path.dirname(first["out_dir"]) == os.path.dirname(second["out_dir"])


def test_request_log_records_exact_request_timing_and_hash_but_never_the_key(monkeypatch):
    _ok(monkeypatch)
    job = _wait(story_jobs.start_render(_draft())["id"])
    rows = _read_lines(os.path.join(job["out_dir"], "requests.jsonl"))
    assert sorted(r["index"] for r in rows) == [1, 2, 3]
    first = next(r for r in rows if r["index"] == 1)
    assert first["request"]["text"] == "Hello there." and first["request"]["reference_id"] == "vsh"
    assert first["status"] == 200 and first["attempts"] == 1 and first["elapsed_ms"] == 12
    assert first["audio"]["sample_rate"] == 44100 and first["audio"]["duration_s"] == pytest.approx(0.2, abs=0.01)
    audio_bytes = open(os.path.join(job["out_dir"], first["file"]), "rb").read()
    assert first["sha256"] == hashlib.sha256(audio_bytes).hexdigest()
    everything = "".join(
        open(os.path.join(job["out_dir"], n), encoding="utf-8").read()
        for n in ("requests.jsonl", "run.log", "job.json", "settings.json", "manifest.json", "story.json")
    )
    assert "sk-super-secret" not in everything and "Authorization" not in everything


def test_run_log_and_manifest_tell_the_story(monkeypatch):
    _ok(monkeypatch)
    job = _wait(story_jobs.start_render(_draft())["id"])
    log = story_jobs.read_log(job["id"])
    assert "Started: 3 lines" in log and "#2 ok: 002_narration_Narrator.wav" in log and "Finished: done" in log
    manifest = json.load(open(os.path.join(job["out_dir"], "manifest.json"), encoding="utf-8"))
    assert manifest["status"] == "done" and manifest["audio_seconds"] == pytest.approx(0.6, abs=0.05)
    assert manifest["chunks"][0]["text"] == "Hello there." and manifest["chunks"][0]["speaker"] == "Shadow"
    settings = json.load(open(os.path.join(job["out_dir"], "settings.json"), encoding="utf-8"))
    assert settings["model"] == "s3-pro-free" and settings["format"] == "wav" and settings["default_voice"] == "vnar"
    assert "base_url" not in settings


def test_job_survives_a_restart_and_shows_in_the_list(monkeypatch):
    _ok(monkeypatch)
    job = _wait(story_jobs.start_render(_draft())["id"])
    story_jobs._jobs.clear()  # a new process knows nothing in memory
    again = story_jobs.get_job(job["id"])
    assert again["status"] == "done" and again["done"] == 3
    rows = story_jobs.list_jobs()
    assert [r["id"] for r in rows] == [job["id"]]
    assert rows[0]["title"] == "The Long Night" and "chunks" not in rows[0]


def test_a_render_cut_off_by_closing_the_app_is_reported_as_interrupted(monkeypatch):
    _ok(monkeypatch)
    job = _wait(story_jobs.start_render(_draft())["id"])
    path = os.path.join(job["out_dir"], "job.json")
    data = json.load(open(path, encoding="utf-8"))
    data["status"] = "running"
    json.dump(data, open(path, "w", encoding="utf-8"))
    story_jobs._jobs.clear()
    assert story_jobs.get_job(job["id"])["status"] == "interrupted"
    assert story_jobs.list_jobs()[0]["status"] == "interrupted"


def test_resume_renders_only_the_unfinished_lines_into_the_same_folder(monkeypatch):
    calls, failed_once = [], []

    def flaky(body, *, meta=None, **_):
        calls.append(body["text"])
        if body["text"] == "He looked around." and not failed_once:
            failed_once.append(True)
            raise client.FishAPIError(400, "bad text")
        if meta is not None:
            meta.update(attempts=1, elapsed_ms=5, status=200)
        return _wav()

    monkeypatch.setattr(client, "synthesize", flaky)
    first = _wait(story_jobs.start_render(_draft())["id"])
    assert first["status"] == "partial" and first["failed"] == 1 and first["joined"] == "story.wav"

    calls.clear()
    story_jobs._jobs.clear()
    resumed = story_jobs.resume_render(first["id"])
    final = _wait(resumed["id"])
    assert calls == ["He looked around."]  # the two finished lines are not sent again
    assert final["status"] == "done" and final["done"] == 3 and final["out_dir"] == first["out_dir"]
    lines = _read_lines(os.path.join(final["out_dir"], "requests.jsonl"))
    assert len(lines) == 4  # the original three plus the retry
    assert "Resumed: 1 lines left" in story_jobs.read_log(first["id"])
    with pytest.raises(ValueError):
        story_jobs.resume_render(first["id"])  # nothing left to do


def test_a_sample_rate_that_differs_from_the_request_is_flagged(monkeypatch):
    _ok(monkeypatch, rate=24000)
    job = _wait(story_jobs.start_render(_draft(sample_rate=44100))["id"])
    assert any("24000 Hz" in w and "44100 Hz" in w for w in job["warnings"])
    assert "WARN" in story_jobs.read_log(job["id"])


def test_failures_are_logged_with_their_http_status(monkeypatch):
    def fake(body, *, meta=None, **_):
        if meta is not None:
            meta.update(attempts=4, elapsed_ms=900, status=429)
        raise client.FishAPIError(429, "rate limited")

    monkeypatch.setattr(client, "synthesize", fake)
    job = _wait(story_jobs.start_render(_draft(max_concurrency=1))["id"])
    row = _read_lines(os.path.join(job["out_dir"], "requests.jsonl"))[0]
    assert row["status"] == 429 and row["attempts"] == 4 and row["error"] == "rate limited"
    assert "failed (HTTP 429)" in story_jobs.read_log(job["id"])


def test_configured_output_folder_is_used_and_listed(monkeypatch, tmp_path):
    _ok(monkeypatch)
    target = tmp_path / "My Stories"
    monkeypatch.setenv("FISH_STORY_OUTPUT_DIR", str(target))
    job = _wait(story_jobs.start_render(_draft())["id"])
    assert job["out_dir"].startswith(str(target))
    story_jobs._jobs.clear()
    assert [r["id"] for r in story_jobs.list_jobs()] == [job["id"]]


@pytest.mark.parametrize("bad", ["", "relative/folder", "   ", "C:\\" if os.name == "nt" else "/"])
def test_output_folder_must_be_a_real_absolute_folder(bad):
    with pytest.raises(ValueError):
        story_jobs.validate_output_dir(bad)


def test_output_folder_is_created_and_checked_writable(tmp_path):
    made = story_jobs.validate_output_dir(str(tmp_path / "a" / "b"))
    assert os.path.isdir(made) and os.listdir(made) == []  # the probe file is removed again
    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    with pytest.raises(ValueError):
        story_jobs.validate_output_dir(str(blocker / "sub"))


def test_unknown_job_ids_and_path_tricks_find_nothing():
    for bad in ("nope", "../../etc", "ZZZZZZZZZZZZ", ""):
        assert story_jobs.get_job(bad) is None
        assert story_jobs.read_log(bad) is None


def test_mixed_sample_rates_are_resampled_into_the_joined_file_not_skipped(monkeypatch):
    def fake(body, *, meta=None, **_):
        return _wav(48000 if body["text"] == "He looked around." else 44100, seconds=0.5)

    monkeypatch.setattr(client, "synthesize", fake)
    job = _wait(story_jobs.start_render(_draft(pause_ms=0))["id"])
    assert job["joined"] == "story.wav"
    data, rate = sf.read(os.path.join(job["out_dir"], "story.wav"))
    assert rate == 44100 and len(data) == pytest.approx(3 * 0.5 * 44100, rel=0.02)
    assert "resampled to 44100 Hz" in story_jobs.read_log(job["id"])
    # The per-line masters keep the rate Fish returned.
    odd = next(c for c in job["chunks"] if c["index"] == 2)
    assert sf.info(os.path.join(job["out_dir"], odd["file"])).samplerate == 48000


def test_same_44100_rate_join_never_resamples(monkeypatch):
    _ok(monkeypatch, rate=44100)
    monkeypatch.setattr(
        story_jobs, "_resample",
        lambda *_: (_ for _ in ()).throw(AssertionError("same-rate clips were resampled")),
    )
    job = _wait(story_jobs.start_render(_draft(sample_rate=44100, pause_ms=0))["id"])
    assert job["joined"] == "story.wav"
    assert sf.info(os.path.join(job["out_dir"], "story.wav")).samplerate == 44100


def test_two_stories_with_the_same_title_get_separate_folders_and_runs_count_up(monkeypatch):
    _ok(monkeypatch)
    a1 = _wait(story_jobs.start_render(_draft("Same"), draft_id="aaaaaa111")["id"])
    b1 = _wait(story_jobs.start_render(_draft("Same"), draft_id="bbbbbb222")["id"])
    a2 = _wait(story_jobs.start_render(_draft("Renamed"), draft_id="aaaaaa111")["id"])
    assert os.path.basename(os.path.dirname(a1["out_dir"])) == "same"
    assert os.path.basename(os.path.dirname(b1["out_dir"])) == "same-2"
    assert os.path.dirname(a2["out_dir"]) == os.path.dirname(a1["out_dir"])
    assert os.path.basename(a2["out_dir"]).startswith("run-002_")


def test_preview_shows_the_exact_requests_without_any_network_or_files(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("preview must not contact Fish")

    monkeypatch.setattr(client, "synthesize", boom)
    out = story_jobs.preview(_draft(speed=1.2, repetition_penalty=1.1, max_new_tokens=512), limit=2)
    assert out["ok"] and out["total"] == 3 and out["shown"] == 2 and out["invalid"] == 0
    first = out["requests"][0]
    assert first["body"]["reference_id"] == "vsh" and first["body"]["prosody"] == {"speed": 1.2, "normalize_loudness": True}
    assert first["body"]["repetition_penalty"] == 1.1 and first["body"]["max_new_tokens"] == 512
    assert first["file"] == "001_Shadow_sun_2.wav"
    assert out["headers"]["model"] == "s3-pro-free" and out["headers"]["Authorization"] == "Bearer <hidden>"
    assert "sk-super-secret" not in json.dumps(out) and "$FISH_API_KEY" in out["curl"]
    assert not os.path.exists(story_jobs.default_output_root())  # nothing was created


def test_request_schema_catches_bad_bodies_and_blocks_the_render(monkeypatch):
    assert story.check_request({"text": "hi", "format": "wav", "latency": "normal", "normalize": True}) == []
    bad = story.check_request({"text": "hi", "format": "flac", "latency": "normal", "normalize": True, "oops": 1})
    assert any(b.startswith("format") for b in bad) and any(b.startswith("oops") for b in bad)
    _ok(monkeypatch)
    monkeypatch.setattr(client, "build_body", lambda *a, **k: {"text": "hi", "format": "flac"})
    with pytest.raises(ValueError, match="Line 1 would be rejected"):
        story_jobs.start_render(_draft())


def test_a_finished_run_reloads_its_draft_and_serves_only_its_own_audio(monkeypatch, tmp_path):
    _ok(monkeypatch)
    job = _wait(story_jobs.start_render(_draft())["id"])
    loaded = story_jobs.load_run(job["id"])
    assert [c["text"] for c in loaded["draft"]["chunks"]] == ["Hello there.", "He looked around.", "Run!"]
    assert loaded["draft"]["settings"]["default_voice"] == "vnar"
    assert all(line["file"] for line in loaded["lines"])
    first = loaded["lines"][0]["file"]
    assert story_jobs.run_audio_path(job["id"], first).endswith(first)
    for bad in ("job.json", "settings.json", "../job.json", "nope.wav"):
        assert story_jobs.run_audio_path(job["id"], bad) is None


def test_a_run_folder_from_anywhere_can_be_opened_listed_and_loaded(monkeypatch, tmp_path):
    _ok(monkeypatch)
    job = _wait(story_jobs.start_render(_draft())["id"])
    moved = tmp_path / "elsewhere" / "run-001_x"
    os.makedirs(moved.parent)
    os.rename(job["out_dir"], moved)  # a run moved out of the output folder, like an archived one
    store = {}
    monkeypatch.setattr("services.settings_store.get_text", lambda k, d=None: store.get(k, d))
    monkeypatch.setattr("services.settings_store.set_text", lambda k, v: store.__setitem__(k, v))
    story_jobs._jobs.clear()
    assert story_jobs.load_run(job["id"]) is None
    row = story_jobs.open_run_folder(str(moved))
    assert row["id"] == job["id"] and row["out_dir"] == str(moved)
    assert [r["out_dir"] for r in story_jobs.list_jobs()] == [str(moved)]
    assert story_jobs.load_run(job["id"])["draft"]["title"] == "The Long Night"


@pytest.mark.parametrize("make", ["relative", "empty", "no-story"])
def test_opening_something_that_is_not_a_run_is_refused(make, tmp_path):
    folder = tmp_path / "x"
    folder.mkdir()
    if make == "no-story":
        (folder / "job.json").write_text(json.dumps({"id": "597d44a297ba"}))
    path = "relative/x" if make == "relative" else str(folder)
    with pytest.raises(ValueError):
        story_jobs.open_run_folder(path)


def test_rendering_remembers_the_voices_used_under_their_board_names(monkeypatch):
    from engines.fish_api import library

    _ok(monkeypatch)
    library.update("vsn", alias="Snuggle (mine)")  # a name you chose is never overwritten by the board's
    job = _wait(story_jobs.start_render(_draft())["id"])
    rows = {r["voice_id"]: r for r in library.list_all()}
    assert set(rows) == {"vsh", "vsn", "vnar"}
    assert rows["vsh"]["alias"] == "sun_2" and rows["vsh"]["lines"] == 1 and rows["vsh"]["uses"] == 1
    assert rows["vsn"]["alias"] == "Snuggle (mine)" and rows["vnar"]["lines"] == 1
    assert all(r["last_used_at"] for r in rows.values()) and job["status"] == "done"


# ── a different Fish model per character or line ──────────────────────────
def _cast_draft(**settings) -> story.Draft:
    d = _draft(**settings)
    d.cast = {"Shadow": "vsh", "Snuggle": "vsn"}
    d.cast_models = {story.NARRATOR_KEY: "s2.1-pro", "Shadow": "drama-3", "Snuggle": "drama-3"}
    return d


def test_model_for_prefers_the_line_then_the_character_then_the_story():
    d = _cast_draft()
    assert [story.model_for(c, d, "s2-pro") for c in d.chunks] == ["drama-3", "s2.1-pro", "drama-3"]
    d.chunks[0].model = "s2.1-pro-free"  # a line's own model wins over its character's
    assert story.model_for(d.chunks[0], d, "s2-pro") == "s2.1-pro-free"
    d.cast_models = {}
    assert story.model_for(d.chunks[1], d, "s2-pro") == "s2-pro"  # nothing mapped: the story's model


def test_each_call_goes_out_with_its_own_model_and_a_multi_speaker_call_never_mixes_models(monkeypatch):
    sent = []

    def fake(body, *, api_key, cfg, transport=None, sleep=None, meta=None):
        sent.append((cfg.model, body["text"]))
        return _wav()

    monkeypatch.setattr(client, "synthesize", fake)
    started = story_jobs.start_render(_cast_draft(request_mode="multi"))
    job = _wait(started["id"])
    assert job["status"] == "done"
    # a (drama-3) | b (s2.1-pro) | c (drama-3): three calls, because one call has one model
    assert sorted(m for m, _ in sent) == ["drama-3", "drama-3", "s2.1-pro"]
    assert {c["id"]: c["model"] for c in job["chunks"]} == {"a": "drama-3", "b": "s2.1-pro", "c": "drama-3"}


def test_adjacent_lines_on_one_model_still_share_a_multi_speaker_call(monkeypatch):
    d = _cast_draft(request_mode="multi")
    d.chunks[1].model = "drama-3"  # now all three lines are drama-3
    plan = story_jobs.preview(d)
    assert plan["total_requests"] == 1 and plan["requests"][0]["model"] == "drama-3"


def test_the_preview_and_plan_show_the_models_and_still_work_without_any_mapping(monkeypatch):
    plan = story.plan(_cast_draft())
    assert plan["models"] == {"drama-3": 2, "s2.1-pro": 1}
    shown = story_jobs.preview(_cast_draft())
    assert [r["model"] for r in shown["requests"]] == ["drama-3", "s2.1-pro", "drama-3"] and 'model: drama-3' in shown["curl"]
    plain = story_jobs.preview(_draft())
    assert {r["model"] for r in plain["requests"]} == {story.effective_config(story.StorySettings()).model}
    bad = _draft()
    bad.chunks[0].model = "not a model!"
    with pytest.raises(Exception):
        story.Draft.model_validate(bad.model_dump())


# ── voice effects: {Internal} is stripped before Fish and the effect is put on the audio that comes back ──
def _fx_draft(**settings) -> story.Draft:
    return story.Draft(
        title="Effects",
        chunks=[story.Chunk(id="a", text="Hello there."),
                story.Chunk(id="b", text="{Internal} [whispering] I should not be here."),
                story.Chunk(id="c", text="Run.", speaker="Shadow", voice="vsh")],
        voices={"vsh": "sun_2", "vnar": "Narrator"}, cast={"Shadow": "vsh"},
        settings=story.StorySettings(**{"request_mode": "single", "default_voice": "vnar", **settings}))


def test_the_effect_tag_is_stripped_from_what_fish_hears_but_fish_tags_are_untouched(monkeypatch):
    sent = []

    def fake(body, *, api_key, cfg, transport=None, sleep=None, meta=None):
        sent.append(body["text"])
        return _wav()

    monkeypatch.setattr(client, "synthesize", fake)
    draft = _fx_draft()
    started = story_jobs.start_render(draft)
    job = _wait(started["id"])
    assert job["status"] == "done"
    assert sorted(sent) == ["Hello there.", "Run.", "[whispering] I should not be here."]  # no {Internal}; [whispering] exactly as written
    assert draft.chunks[1].text.startswith("{Internal}")  # the board still shows the tag
    by_id = {c["id"]: c for c in job["chunks"]}
    assert by_id["b"]["effect"] == "inner_monologue" and by_id["a"]["effect"] is None


def test_the_effect_is_applied_to_the_audio_that_comes_back_and_the_untouched_take_is_kept(monkeypatch, tmp_path):
    from engines.qwen3_studio import effects

    calls = []

    def fake_apply(src, dst, effect, rate, **k):
        calls.append((os.path.basename(src), os.path.basename(dst), effect))
        import shutil
        shutil.copyfile(src, dst)

    _ok(monkeypatch)
    monkeypatch.setattr(effects, "apply", fake_apply)
    job = _wait(story_jobs.start_render(_fx_draft())["id"])
    assert job["status"] == "done" and len(calls) == 1 and calls[0][2] == "inner_monologue"
    effect_line = next(c for c in job["chunks"] if c["id"] == "b")
    assert effect_line["file"].endswith(".wav") and effect_line["effect_error"] is None
    from engines.qwen3_studio import effects as _fx
    assert os.path.isfile(os.path.join(_fx.dry_folder(job["out_dir"]), calls[0][0]))  # the response exactly as Fish sent it
    assert not os.path.exists(os.path.join(job["out_dir"], "dry"))  # nothing but finished files inside the run folder
    assert os.path.isfile(os.path.join(job["out_dir"], effect_line["file"]))


def test_a_failed_effect_leaves_the_fish_audio_as_the_line_and_says_why(monkeypatch):
    from engines.qwen3_studio import effects

    _ok(monkeypatch)
    monkeypatch.setattr(effects, "apply", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no rubberband")))
    job = _wait(story_jobs.start_render(_fx_draft())["id"])
    line = next(c for c in job["chunks"] if c["id"] == "b")
    assert job["status"] == "done" and line["status"] == "done" and "no rubberband" in line["effect_error"]
    assert os.path.isfile(os.path.join(job["out_dir"], line["file"]))


def test_a_character_or_the_narrator_can_have_an_effect_and_calls_never_mix_effects(monkeypatch):
    d = _fx_draft(request_mode="multi")
    d.cast_effects = {"Shadow": "ghost"}
    assert [story.spoken_and_effect(c, d)[1] for c in d.chunks] == [None, "inner_monologue", "ghost"]
    plan = story_jobs.preview(d)
    assert [r["effect"] for r in plan["requests"]] == [None, "inner_monologue", "ghost"]  # three calls: one effect per call
    bad = _fx_draft()
    bad.cast_effects = {"Shadow": "nope"}
    with pytest.raises(ValueError, match="effect"):
        story_jobs.start_render(bad)


# ── replace lines inside a finished run / change an effect without a new Fish call ──
def _voiced_draft(**settings) -> story.Draft:
    return story.Draft(
        title="Replace",
        chunks=[story.Chunk(id="a", text="Hello there."),
                story.Chunk(id="b", text="He looked around.", speaker="Shadow"),
                story.Chunk(id="c", text="Run.")],
        voices={"vnar": "Narrator", "vsh": "sun_2", "vok": "right_voice"},
        cast={"Shadow": "vsh"},
        settings=story.StorySettings(**{"request_mode": "single", "default_voice": "vnar", **settings}))


def _finished_run(monkeypatch, draft=None):
    _ok(monkeypatch)
    started = story_jobs.start_render(draft or _voiced_draft())
    job = _wait(started["id"])
    assert job["status"] == "done"
    return job


def _read(run_dir, name):
    return json.load(open(os.path.join(run_dir, name), encoding="utf-8"))


def test_a_line_with_the_wrong_voice_is_replaced_in_the_same_run_and_every_record_follows(monkeypatch):
    job = _finished_run(monkeypatch)
    run_dir = job["out_dir"]
    old_b = next(c for c in job["chunks"] if c["id"] == "b")
    assert old_b["voice_name"] == "sun_2" and os.path.isfile(os.path.join(run_dir, old_b["file"]))
    other_hash = {c["id"]: c["sha256"] for c in job["chunks"] if c["id"] != "b"}
    sent = []

    def fake(body, *, api_key, cfg, transport=None, sleep=None, meta=None):
        sent.append((body["reference_id"], body["text"]))
        if meta is not None:
            meta.update(attempts=1, elapsed_ms=5, status=200, content_type="audio/wav")
        return _wav(seconds=0.5)

    monkeypatch.setattr(client, "synthesize", fake)
    board = _voiced_draft()
    board.cast = {"Shadow": "vok"}  # the fix: map the character to the right voice
    story_jobs.replace_lines(job["id"], board, ["b"])
    done = _wait(job["id"])
    assert done["status"] == "done" and sent == [("vok", "He looked around.")]  # only that line went to Fish, as one call
    chunks = {c["id"]: c for c in done["chunks"]}
    assert chunks["b"]["voice_name"] == "right_voice" and chunks["b"]["file"] == "002_Shadow_right_voice.wav"
    assert chunks["b"]["sha256"] != old_b["sha256"] and chunks["b"]["replaced_at"]
    assert {i: chunks[i]["sha256"] for i in other_hash} == other_hash  # the other lines are untouched
    folder = os.listdir(run_dir)
    assert "002_Shadow_right_voice.wav" in folder and old_b["file"] not in folder  # one run folder, the old name is gone from it
    kept = os.listdir(story_jobs.replaced_folder(run_dir))
    assert len(kept) == 1 and kept[0].startswith("002_Shadow_sun_2.") and kept[0].endswith(".wav")  # the old audio is still on disk, outside
    # the records
    assert _read(run_dir, "manifest.json")["chunks"][1]["voice_name"] == "right_voice"
    assert _read(run_dir, "job.json")["chunks"][1]["file"] == "002_Shadow_right_voice.wav"
    assert _read(run_dir, "story.json")["draft"]["cast"] == {"Shadow": "vok"}
    log = [json.loads(l) for l in open(os.path.join(run_dir, "requests.jsonl"), encoding="utf-8") if l.strip()]
    assert log[-1]["replacement"] is True and log[-1]["request"]["reference_id"] == "vok" and len(log) == 4
    assert "Replacing 1 line" in open(os.path.join(run_dir, "run.log"), encoding="utf-8").read()
    assert done["joined"] and os.path.isfile(os.path.join(run_dir, done["joined"]))  # story.wav is rebuilt from the new set


def test_a_text_fix_with_the_same_voice_overwrites_the_same_file_and_keeps_a_copy(monkeypatch):
    job = _finished_run(monkeypatch)
    run_dir = job["out_dir"]
    old = next(c for c in job["chunks"] if c["id"] == "c")
    board = _voiced_draft()
    board.chunks[2].text = "Run now!"
    _ok(monkeypatch, rate=44100)
    story_jobs.replace_lines(job["id"], board, ["c"])
    done = _wait(job["id"])
    new = next(c for c in done["chunks"] if c["id"] == "c")
    assert new["file"] == old["file"] and len(os.listdir(story_jobs.replaced_folder(run_dir))) == 1
    assert _read(run_dir, "story.json")["draft"]["chunks"][2]["text"] == "Run now!"


def test_a_failed_replacement_keeps_the_old_audio_and_says_why(monkeypatch):
    job = _finished_run(monkeypatch)
    run_dir = job["out_dir"]
    old = next(c for c in job["chunks"] if c["id"] == "b")

    def boom(body, *, api_key, cfg, transport=None, sleep=None, meta=None):
        raise client.FishAPIError(400, "bad request")

    monkeypatch.setattr(client, "synthesize", boom)
    board = _voiced_draft()
    board.cast = {"Shadow": "vok"}
    story_jobs.replace_lines(job["id"], board, ["b"])
    done = _wait(job["id"])
    line = next(c for c in done["chunks"] if c["id"] == "b")
    assert line["status"] == "done" and line["file"] == old["file"] and line["sha256"] == old["sha256"] and "bad request" in line["replace_error"]
    assert os.path.isfile(os.path.join(run_dir, old["file"]))
    assert _read(run_dir, "story.json")["draft"]["cast"] == {"Shadow": "vsh"}  # the record still describes the audio that is there
    assert done["status"] == "done" and "keep their old audio" in done["message"]  # every line still has audio, so the run is not "partial"


def test_replace_refuses_unknown_lines_a_missing_confirm_and_a_running_render(monkeypatch):
    job = _finished_run(monkeypatch)
    with pytest.raises(ValueError, match="not part of that run"):
        story_jobs.replace_lines(job["id"], _voiced_draft(), ["nope"])
    with pytest.raises(ValueError, match="at least one line"):
        story_jobs.replace_lines(job["id"], _voiced_draft(), [])
    board = _voiced_draft()
    board.chunks = board.chunks[:1]
    with pytest.raises(ValueError, match="not on the board"):
        story_jobs.replace_lines(job["id"], board, ["b"])
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.dependencies import require_admin
    from api.routers import fish_story as router

    app = FastAPI()
    app.include_router(router.router)
    app.dependency_overrides[require_admin] = lambda: None
    c = TestClient(app, headers={"Sec-Fetch-Site": "same-origin"})
    r = c.post(f"/api/fish/story/jobs/{job['id']}/replace", json={"confirm": False, "draft": _voiced_draft().model_dump(), "chunk_ids": ["b"]})
    assert r.status_code == 422


def test_the_effect_of_a_finished_line_can_be_added_changed_and_removed_without_asking_fish_again(monkeypatch):
    import shutil
    from engines.qwen3_studio import effects

    job = _finished_run(monkeypatch)
    run_dir = job["out_dir"]
    original = next(c for c in job["chunks"] if c["id"] == "c")
    monkeypatch.setattr(client, "synthesize", lambda *a, **k: (_ for _ in ()).throw(AssertionError("Fish must not be called")))
    applied = []

    def fake_apply(src, dst, effect, rate, **k):
        applied.append((effect, os.path.dirname(src)))
        shutil.copyfile(src, dst)

    monkeypatch.setattr(effects, "apply", fake_apply)
    board = _voiced_draft()
    board.chunks[2].text = "{Internal} Run."  # add the effect afterwards, as a tag
    done = story_jobs.reapply_effects(job["id"], board, ["c"])
    line = next(c for c in done["chunks"] if c["id"] == "c")
    assert line["effect"] == "inner_monologue" and line["dry_file"] == original["file"] and applied == [("inner_monologue", effects.dry_folder(run_dir))]
    assert os.path.isfile(os.path.join(effects.dry_folder(run_dir), original["file"]))  # the untouched response is kept outside the run folder
    assert _read(run_dir, "manifest.json")["chunks"][2]["effect"] == "inner_monologue"
    assert _read(run_dir, "story.json")["draft"]["chunks"][2]["text"] == "{Internal} Run."
    # change it to another effect: taken from the untouched response again
    board.chunks[2].text = "{ghost} Run."
    story_jobs.reapply_effects(job["id"], board, ["c"])
    assert applied[-1] == ("ghost", effects.dry_folder(run_dir))
    # remove it: the untouched response is the line again
    board.chunks[2].text = "Run."
    back = story_jobs.reapply_effects(job["id"], board, ["c"])
    line = next(c for c in back["chunks"] if c["id"] == "c")
    assert line["effect"] is None and line["sha256"] == original["sha256"] and line["file"] == original["file"]


# ── S3 Pro ───────────────────────────────────────────────────────────────
def test_s3_pro_renders_single_and_multi_speaker_calls(monkeypatch):
    sent = []

    def fake(body, *, cfg, **_):
        sent.append((cfg.model, body["reference_id"]))
        return _wav()

    monkeypatch.setattr(client, "synthesize", fake)
    d = _draft(request_mode="multi", model="s3-pro-free")
    assert story.plan(d)["warnings"] == []
    assert _wait(story_jobs.start_render(d)["id"])["status"] == "done"
    assert sent == [("s3-pro-free", ["vsh", "vnar", "vsn"])]


def test_preview_says_which_tuning_s3_pro_ignores():
    d = _draft(model="s3-pro", temperature=0.5, chunk_length=200)
    assert all("temperature, chunk_length" in r["notes"][0] for r in story_jobs.preview(d)["requests"])
    d.settings.model = "s2.1-pro"
    assert all(r["notes"] == [] for r in story_jobs.preview(d)["requests"])


def test_a_response_without_speech_is_a_failed_line_not_a_done_one(monkeypatch):
    monkeypatch.setattr(client, "synthesize",
                        lambda body, **_: _wav(seconds=0) if body["text"] == "Run!" else _wav())
    job = _wait(story_jobs.start_render(_draft(model="s3-pro"))["id"])
    last = next(c for c in job["chunks"] if c["id"] == "c")
    assert job["status"] == "partial" and job["done"] == 2
    assert last["status"] == "failed" and "no speech" in last["error"]
