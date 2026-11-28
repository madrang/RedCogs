"""The send_file tool: an agent-written text file to the current channel."""

import asyncio
import io
import logging
import re
import shutil

import discord

log = logging.getLogger("red.agenteliza")

# Base Discord upload limit (25 MiB), for direct messages.
# A guild channel reports its own limit in guild.filesize_limit (boosted servers get more).
FILE_SEND_DM_MAX_BYTES = 26_214_400
# The lossless audio files that stand in as an MP3 when they sit over the upload limit of their channel.
LOSSLESS_AUDIO_SUFFIXES = (".flac", ".wav")
# The bitrate of the stand-in MP3: the top constant bitrate of the format.
MP3_BITRATE = "320k"
# The time budget of one encode in seconds. An encode takes seconds, so a run past the budget is a hang.
ENCODE_TIMEOUT_SECONDS = 240
# The cause text that rides the post error of a lossless file the host could not encode.
UNFIT_TEXT = "the host could not encode it to MP3 (the log of the bot names the cause)"

# The files posted per channel id since the load of the module. The reply
# stream reads the count between segments: a tool that posts a file below
# the open message seals it, because Discord renders the attachments of a
# message under its text, and an edit after the file would rewrite the
# timeline of the answer.
_CHANNEL_POSTS: dict[int, int] = {}


def channel_post_count(channel_id: int) -> int:
    """The number of files posted to a channel through post_file."""
    return _CHANNEL_POSTS.get(channel_id, 0)


def upload_limit(channel) -> int:
    """The upload limit of a channel in bytes: the limit of its guild, the base limit in a direct message."""
    guild = getattr(channel, "guild", None)
    return guild.filesize_limit if guild is not None else FILE_SEND_DM_MAX_BYTES


async def _encode_mp3(data: bytes) -> bytes | None:
    """The MP3 encoding of an audio file, through the ffmpeg of the host from stdin to stdout.
       None when the host carries no ffmpeg, when the encode fails, or when the encode runs past its time budget.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        log.warning("The encode of an audio file found no ffmpeg on the PATH of the host.")
        return None
    process = None
    try:
        process = await asyncio.create_subprocess_exec(
            ffmpeg, "-hide_banner", "-loglevel", "error"
          , "-i", "pipe:0", "-map", "0:a:0"
          , "-codec:a", "libmp3lame", "-b:a", MP3_BITRATE, "-f", "mp3", "pipe:1"
          , stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        async with asyncio.timeout(ENCODE_TIMEOUT_SECONDS):
            out, err = await process.communicate(data)
    except TimeoutError:
        process.kill()
        log.warning("The encode of an audio file ran past its %d s time budget.", ENCODE_TIMEOUT_SECONDS)
        return None
    except OSError as e:
        log.warning("The encode of an audio file could not run ffmpeg: %s", e)
        return None
    if process.returncode != 0 or not out:
        log.warning(
            "The encode of an audio file failed (%s exit %s): %s"
            , ffmpeg, process.returncode, err[-500:].decode("utf-8", "replace")
        )
        return None
    return out


async def fit_upload(channel, name: str, data: bytes) -> tuple[str, bytes, str | None]:
    """The file to post: an oversize lossless audio file as an MP3, every other file as it is.
       The third answer carries a cause text when the encode fails, None otherwise.
       A lossless source loses nothing at its first encoding.
       A missing ffmpeg or a failed encode keeps the original file, and the post then refuses it over the limit.
    """
    limit = upload_limit(channel)
    if len(data) <= limit:
        log.info("The file %s holds %d bytes, under the upload limit of %d bytes: it posts as it is.", name, len(data), limit)
        return name, data, None
    if not name.lower().endswith(LOSSLESS_AUDIO_SUFFIXES):
        log.info(
            "The file %s holds %d bytes, over the upload limit of %d bytes, and is no lossless audio file: it posts as it is."
            , name, len(data), limit,
        )
        return name, data, None
    encoded = await _encode_mp3(data)
    if encoded is None:
        log.warning(
            "The file %s keeps its %d bytes over the upload limit of %d bytes: the encode answered nothing."
            , name, len(data), limit,
        )
        return name, data, UNFIT_TEXT
    fitted = f"{name.rsplit('.', 1)[0]}.mp3"
    log.info(
        "The file %s holds %d bytes, over the upload limit of %d bytes: it stands in as %s at %s (%d bytes)."
        , name, len(data), limit, fitted, MP3_BITRATE, len(encoded),
    )
    return fitted, encoded, None


async def post_file(channel, data: bytes, name: str, caption: str | None = None) -> str:
    """Post one file to a channel: the permission check, the upload limit,
    the send. Return the result text. The send_file tool and the native
    provider tools share this path."""
    guild = getattr(channel, "guild", None)
    if guild is not None and guild.me is not None and not channel.permissions_for(guild.me).attach_files:
        return "Error: I do not have the permission to attach files in this channel."
    limit = upload_limit(channel)
    if len(data) > limit:
        return (
            f"Error: the file holds {len(data)} bytes, over the Discord upload limit of this channel "
            f"({limit} bytes). Split the content into smaller files."
        )
    try:
        sent = await channel.send(content=caption or None, file=discord.File(io.BytesIO(data), filename=name))
    except (discord.Forbidden, discord.HTTPException) as e:
        return f"Error: the file send failed: {e}."
    _CHANNEL_POSTS[channel.id] = _CHANNEL_POSTS.get(channel.id, 0) + 1
    # The posted URL names the file for the follow-ups of the agent (an
    # image edit or a vision call). It is signed and expires after about
    # 24 hours.
    url = sent.attachments[0].url if sent.attachments else ""
    return f"The file {name} ({len(data)} bytes) has been sent.{f' {url}' if url else ''}"


class FileTools:
    """The send_file tool."""

    def file_tools(self) -> list:
        """The OpenAI function schema of the file tool."""
        return [
            {
                "type": "function"
                , "function": {
                    "name": "send_file"
                    , "description": (
                        "Send a file to the current conversation. Do not repeat the file content in your answer."
                    )
                    , "parameters": {
                        "type": "object"
                        , "properties": {
                            "filename": {
                                "type": "string"
                                , "description": "The file name with its extension."
                            }
                            , "content": {
                                "type": "string"
                                , "description": "The full text of the file. path overrides this value."
                            }
                            , "path": {
                                "type": "string"
                                , "description": "The workspace path of a file written earlier. Overrides content."
                            }
                            , "caption": {
                                "type": "string"
                                , "description": "An optional text message sent with the file."
                            }
                        }
                        , "required": ["filename"]
                    }
                }
            }
        ]

    async def _tool_send_file(self, arguments: dict, *, guild_id, channel_id, user_id) -> str:
        filename = arguments.get("filename")
        if not isinstance(filename, str) or not filename.strip():
            return "Error: the filename must be a non-empty string."
        # The name is cosmetic on Discord: keep one clean path-less part.
        name = re.sub(r"[\\/\x00-\x1f]+", "_", filename).strip(" .")[:100]
        if not name:
            return "Error: the filename has no usable characters."
        path = arguments.get("path")
        content = arguments.get("content")
        caption = arguments.get("caption")
        if caption is not None and not isinstance(caption, str):
            return "Error: the caption must be a string."
        if caption and len(caption) > 2000:
            return "Error: the caption is over 2000 characters, the Discord message limit."
        if path is not None:
            # A workspace file: confined to the folder of this conversation.
            if not isinstance(path, str) or not path.strip():
                return "Error: the path must be a non-empty string."
            if self.workspace is None:
                return "Error: the workspace is not available."
            session_id = channel_id if guild_id is not None else user_id
            target = self.workspace.resolve(session_id, path.strip())
            if target is None:
                return f"Error: the path {path.strip()!r} is invalid."
            if not target.is_file():
                return f"Error: the workspace has no file at {path!r}. List the files with file_list."
            try:
                data = await asyncio.to_thread(target.read_bytes)
            except OSError as e:
                return f"Error: the read failed: {e}."
            if not data:
                return "Error: the workspace file is empty."
            await asyncio.to_thread(self.workspace.touch, target)
        else:
            if not isinstance(content, str) or not content:
                return "Error: the content must be a non-empty string, or give the workspace path of a file."
            data = content.encode("utf-8", errors="replace")
        channel = await self.channel_getter(channel_id) if self.channel_getter else None
        if channel is None:
            return "Error: the current channel is unknown."
        return await post_file(channel, data, name, caption)
