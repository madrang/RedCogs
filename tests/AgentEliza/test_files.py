"""The file posting path: the per-channel ledger the reply stream reads, the upload fit of an oversize audio file."""

import asyncio
import io
import shutil
import wave
from types import SimpleNamespace

import pytest

import AgentEliza.tools.files as files
from AgentEliza.tools.files import channel_post_count, fit_upload, post_file


class _Channel:
    """The direct-message stand-in: no guild, a plain send."""

    def __init__(self, channel_id: int):
        self.id = channel_id
        self.guild = None

    async def send(self, content=None, file=None):
        # One distinct id per test: the ledger is module state.
        return SimpleNamespace(
            attachments=[SimpleNamespace(url="https://example.invalid/file.txt")] if file else []
        )


class _NoAttachChannel(_Channel):
    """The guild stand-in that lost the attach permission."""

    def __init__(self, channel_id: int):
        super().__init__(channel_id)
        self.guild = SimpleNamespace(me=True, filesize_limit=26_214_400)

    def permissions_for(self, member):
        return SimpleNamespace(attach_files=False)


class _LimitChannel(_Channel):
    """The guild stand-in with an upload limit of its own."""

    def __init__(self, channel_id: int, limit: int):
        super().__init__(channel_id)
        self.guild = SimpleNamespace(me=True, filesize_limit=limit)


class _Process:
    """The ffmpeg stand-in: the stdin it took, a scripted exit code and answer."""

    def __init__(self, code: int = 0, out: bytes = b"mp3bytes"):
        self.returncode = code
        self.out = out
        self.taken: list = []
        self.killed = False

    async def communicate(self, data):
        self.taken.append(data)
        return self.out, b"an error text"

    def kill(self):
        self.killed = True


def _host_ffmpeg(monkeypatch, process: _Process) -> list:
    """Patch the host as carrying ffmpeg. The returned list takes the spawn calls."""
    calls: list = []

    async def spawn(*argv, **kwargs):
        calls.append((argv, kwargs))
        return process

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    return calls


async def test_a_successful_post_counts_for_its_channel() -> None:
    before = channel_post_count(990001)
    result = await post_file(_Channel(990001), b"data", "a.txt")
    assert result.startswith("The file a.txt")
    assert channel_post_count(990001) == before + 1


async def test_other_channels_stay_unaffected() -> None:
    before = channel_post_count(990002)
    await post_file(_Channel(990003), b"data", "b.txt")
    assert channel_post_count(990002) == before


async def test_a_refused_post_does_not_count() -> None:
    before = channel_post_count(990004)
    result = await post_file(_NoAttachChannel(990004), b"data", "c.txt")
    assert result.startswith("Error: I do not have the permission")
    assert channel_post_count(990004) == before


async def test_an_oversize_lossless_file_stands_in_as_an_mp3(monkeypatch) -> None:
    process = _Process()
    calls = _host_ffmpeg(monkeypatch, process)
    payload = b"f" * 200
    # The file sits over the limit of the channel: the encode answers an MP3 under the same stem.
    name, data, unfit = await fit_upload(_LimitChannel(990010, 100), "ace-step-15-00ff.flac", payload)
    assert (name, data, unfit) == ("ace-step-15-00ff.mp3", b"mp3bytes", None)
    # The encode runs ffmpeg from stdin to stdout, over the first audio stream, at the stand-in bitrate.
    argv, kwargs = calls[0]
    assert argv[0] == "/usr/bin/ffmpeg"
    assert argv[argv.index("-i") + 1] == "pipe:0"
    assert argv[argv.index("-map") + 1] == "0:a:0"
    assert argv[argv.index("-codec:a") + 1] == "libmp3lame"
    assert argv[argv.index("-b:a") + 1] == "320k"
    assert argv[argv.index("-f") + 1] == "mp3"
    assert argv[-1] == "pipe:1"
    assert kwargs["stdin"] == asyncio.subprocess.PIPE
    assert kwargs["stdout"] == asyncio.subprocess.PIPE
    assert process.taken == [payload]


async def test_a_file_under_the_limit_stays_as_it_is(monkeypatch) -> None:
    async def never(data):
        raise AssertionError("a file under the limit takes no encode")

    monkeypatch.setattr(files, "_encode_mp3", never)
    payload = b"f" * 200
    assert await fit_upload(_LimitChannel(990011, 200), "song.flac", payload) == ("song.flac", payload, None)


async def test_an_oversize_lossy_file_stays_as_it_is(monkeypatch) -> None:
    async def never(data):
        raise AssertionError("a lossy file takes no encode")

    monkeypatch.setattr(files, "_encode_mp3", never)
    payload = b"f" * 200
    for name in ("song.mp3", "song.m4a", "notes.flac.txt"):
        assert await fit_upload(_LimitChannel(990012, 100), name, payload) == (name, payload, None)


async def test_an_oversize_lossless_file_stays_as_it_is_without_a_working_encode(monkeypatch) -> None:
    payload = b"f" * 200
    channel = _LimitChannel(990013, 100)
    # The host carries no ffmpeg.
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert await files._encode_mp3(payload) is None
    assert await fit_upload(channel, "song.flac", payload) == ("song.flac", payload, files.UNFIT_TEXT)
    # The encode fails.
    _host_ffmpeg(monkeypatch, _Process(code=1, out=b""))
    assert await files._encode_mp3(payload) is None
    assert await fit_upload(channel, "song.flac", payload) == ("song.flac", payload, files.UNFIT_TEXT)


async def test_an_encode_past_its_time_budget_dies(monkeypatch) -> None:
    class _Stuck(_Process):
        async def communicate(self, data):
            await asyncio.sleep(10)

    process = _Stuck()
    _host_ffmpeg(monkeypatch, process)
    monkeypatch.setattr(files, "ENCODE_TIMEOUT_SECONDS", 0.05)
    assert await files._encode_mp3(b"f") is None
    assert process.killed


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="The host carries no ffmpeg.")
async def test_the_real_encode_answers_an_mp3() -> None:
    # One second of noise as a PCM wave file.
    sink = io.BytesIO()
    with wave.open(sink, "wb") as wave_file:
        wave_file.setnchannels(2)
        wave_file.setsampwidth(2)
        wave_file.setframerate(44100)
        wave_file.writeframes(b"\x00\x01\xfe\xff" * 44100)
    out = await files._encode_mp3(sink.getvalue())
    # The MP3 opens on its ID3 tag.
    assert out is not None and out[:3] == b"ID3"
