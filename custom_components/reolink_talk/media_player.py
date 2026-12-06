from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from homeassistant.components.media_player import (
    MediaPlayerDeviceClass,
    MediaPlayerEntity,
    MediaPlayerEntityFeature,
    MediaPlayerState,
)
from homeassistant.config_entries import ConfigEntry, ConfigEntryState
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import CONF_CHANNEL, CONF_REOLINK_ENTRY_IDS, DEFAULT_CHANNEL, DOMAIN
from .talk import (
    ffmpeg_to_pcm_s16le,
    fetch_bytes,
    ima_adpcm_encode_dvi_blocks,
    parse_talk_ability,
    stream_adpcm,
    stream_pcm,
    talk_playback,
)

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReolinkTarget:
    host: str
    http_port: int | None
    use_https: bool | None
    port: int
    username: str
    password: str
    title: str
    channel: int


@dataclass
class _MusicPlayback:
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    segment: asyncio.Task[None] | None = None
    paused: bool = False
    started: bool = False


async def async_setup_entry(
    hass: HomeAssistant, entry: ConfigEntry, async_add_entities: AddConfigEntryEntitiesCallback
) -> None:
    reolink_entry_ids: list[str] = entry.options.get(CONF_REOLINK_ENTRY_IDS, [])
    if not reolink_entry_ids:
        # Be resilient: on first install or after entry migrations, options can
        # be empty. Default to all loaded Reolink config entries.
        reolink_entry_ids = [e.entry_id for e in hass.config_entries.async_entries("reolink")]
    channel: int = int(entry.options.get(CONF_CHANNEL, DEFAULT_CHANNEL))

    reolink_entries = {e.entry_id: e for e in hass.config_entries.async_entries("reolink")}

    entities: list[ReolinkTalkPlayer] = []
    for reolink_entry_id in reolink_entry_ids:
        re_entry = reolink_entries.get(reolink_entry_id)
        if re_entry is None:
            continue
        # Human-friendly name. The entity_id is controlled by the entity registry
        # (unique_id), so changing the name will not break existing installs.
        title = re_entry.title or reolink_entry_id
        mp_name = f"Reolink Talk {title}"
        data = re_entry.data
        try:
            target = ReolinkTarget(
                host=data["host"],
                http_port=data.get("port"),
                use_https=data.get("use_https"),
                port=int(data.get("baichuan_port", 9000)),
                username=data["username"],
                password=data["password"],
                title=re_entry.title,
                channel=channel,
            )
        except KeyError:
            continue
        entities.append(ReolinkTalkPlayer(hass, reolink_entry_id, target, mp_name))

    async_add_entities(entities, update_before_add=False)


class ReolinkTalkPlayer(MediaPlayerEntity):
    # Add BROWSE_MEDIA because some frontend pickers filter to "browsable"
    # players even though we only need PLAY_MEDIA for TTS/MP3 playback.
    _attr_supported_features = (
        MediaPlayerEntityFeature.PLAY_MEDIA
        | MediaPlayerEntityFeature.VOLUME_SET
        | MediaPlayerEntityFeature.BROWSE_MEDIA
        | MediaPlayerEntityFeature.STOP
        | MediaPlayerEntityFeature.PLAY
        | MediaPlayerEntityFeature.PAUSE
        | MediaPlayerEntityFeature.MEDIA_ANNOUNCE
    )
    _attr_media_content_type = None
    _attr_icon = "mdi:cctv"
    _attr_state = MediaPlayerState.IDLE
    # Some UI target pickers filter media_players to "speaker"-like devices.
    _attr_device_class = MediaPlayerDeviceClass.SPEAKER

    def __init__(self, hass: HomeAssistant, reolink_entry_id: str, target: ReolinkTarget, mp_name: str) -> None:
        self.hass = hass
        self._reolink_entry_id = reolink_entry_id
        self._target = target
        # Keep entity_id stable and automation-friendly by controlling the base name.
        # This is intentionally aligned to the user's previous YAML media_player names.
        self._attr_name = mp_name
        self._attr_unique_id = f"{DOMAIN}:{reolink_entry_id}:{target.channel}"
        self._attr_volume_level = 1.0
        self._lock = asyncio.Lock()
        self._volume_lock = asyncio.Lock()
        self._hardware_volume_active = False
        self._last_camera_volume: int | None = None
        self._settled_volume = 1.0
        self._volume_requests: dict[object, float] = {}
        self._unsubscribe_camera_volume: Callable[[], None] | None = None
        self._last_ability = None
        # Set while an announcement is streaming; setting it aborts playback.
        self._cancel_playback: asyncio.Event | None = None
        self._music: _MusicPlayback | None = None
        self._music_tasks: set[asyncio.Task[None]] = set()
        self._pending_clips = 0
        # Keep the Baichuan connection warm after the startup capability probe.
        # Creating and logging into a new Host for every short announcement was
        # a significant part of the audible start delay.
        self._talk_host = None
        self._unloading = False

    async def async_added_to_hass(self) -> None:
        if (entry := self.hass.config_entries.async_get_entry(self._reolink_entry_id)) is not None:
            self.async_on_remove(entry.async_on_state_change(self._bind_camera_volume))
            self.async_on_remove(self._unbind_camera_volume)
            self._bind_camera_volume()

        # Lightweight, best-effort probe to decide if the camera supports talk.
        # We keep the entity available even if the probe fails (camera offline),
        # but if the camera explicitly reports a non-ADPCM talk type, we mark it
        # unavailable to avoid confusion.
        try:
            await self._probe_ability(timeout_s=3.0)
        except Exception:
            # Do not retain a partially logged-in client: reolink_aio rate
            # limits repeated login attempts on the same instance after a
            # failure, which would otherwise delay the first real playback.
            host, self._talk_host = self._talk_host, None
            if host is not None:
                try:
                    await host.logout()
                except Exception:
                    pass
            # Offline or transient failure; do not mark unavailable.
            return

    async def async_will_remove_from_hass(self) -> None:
        """Cancel playback and release the warm Baichuan session on unload."""
        self._unloading = True
        await self.async_media_stop()
        async with self._lock:
            host, self._talk_host = self._talk_host, None
            if host is not None:
                try:
                    await host.logout()
                except Exception:  # best-effort cleanup during shutdown
                    pass

    async def async_browse_media(self, media_content_type=None, media_content_id=None):
        """Expose the standard HA media-source tree (includes TTS providers)."""
        from homeassistant.components import media_source

        # No custom filter here: we explicitly want to keep TTS providers visible
        # in the media browser for this player.
        return await media_source.async_browse_media(self.hass, media_content_id)

    @callback
    def _unbind_camera_volume(self) -> None:
        if self._unsubscribe_camera_volume is not None:
            self._unsubscribe_camera_volume()
            self._unsubscribe_camera_volume = None
        self._last_camera_volume = None
        self._hardware_volume_active = False

    @callback
    def _bind_camera_volume(self) -> None:
        self._unbind_camera_volume()
        entry = self.hass.config_entries.async_get_entry(self._reolink_entry_id)
        if entry is None or entry.state is not ConfigEntryState.LOADED:
            return
        if (data := getattr(entry, "runtime_data", None)) is None:
            return
        host = data.host
        channel = self._target.channel
        callback_id = f"{self._attr_unique_id}:volume"
        host.async_register_update_cmd("GetAudioCfg", channel)
        host.api.baichuan.register_callback(callback_id, self._sync_camera_volume, 264, channel)
        unsubscribe_updates = data.device_coordinator.async_add_listener(self._sync_camera_volume)

        @callback
        def unsubscribe() -> None:
            unsubscribe_updates()
            host.api.baichuan.unregister_callback(callback_id)
            host.async_unregister_update_cmd("GetAudioCfg", channel)

        self._unsubscribe_camera_volume = unsubscribe
        self._sync_camera_volume()

    def _camera_volume_control(self):
        entry = self.hass.config_entries.async_get_entry(self._reolink_entry_id)
        if entry is None or entry.state is not ConfigEntryState.LOADED:
            return None
        if (data := getattr(entry, "runtime_data", None)) is None:
            return None
        api = data.host.api
        for setting in ("volume_speak", "volume"):
            if api.supported(self._target.channel, setting):
                return api, setting
        return None

    @callback
    def _publish_volume(self) -> None:
        # Show the latest pending request without losing the settled value.
        volume = next(reversed(self._volume_requests.values()), self._settled_volume)
        if self._attr_volume_level != volume:
            self._attr_volume_level = volume
            self.async_write_ha_state()

    @callback
    def _sync_camera_volume(self, *, confirmed_write: bool = False) -> None:
        if (control := self._camera_volume_control()) is None:
            return
        api, setting = control
        try:
            camera_volume = getattr(api, setting)(self._target.channel)
        except KeyError:
            # Some firmware advertises an audio config without a speaker volume.
            return
        if camera_volume is None or (not confirmed_write and camera_volume == self._last_camera_volume):
            return
        self._last_camera_volume = camera_volume
        self._hardware_volume_active = True
        self._settled_volume = camera_volume / 100
        self._publish_volume()

    async def async_set_volume_level(self, volume: float) -> None:
        from reolink_aio.exceptions import ReolinkError

        volume = max(0.0, min(1.0, float(volume)))
        request = object()
        self._volume_requests[request] = volume
        self._publish_volume()

        try:
            async with self._volume_lock:
                # Skip slider steps superseded by a still-pending request.
                if next(reversed(self._volume_requests)) is not request:
                    return
                if (control := self._camera_volume_control()) is None:
                    self._hardware_volume_active = False
                    self._settled_volume = volume
                    return

                api, setting = control
                error = None
                try:
                    await api.set_volume(self._target.channel, **{setting: round(volume * 100)})
                except (ReolinkError, TimeoutError) as err:
                    error = err

                # A reload can replace the native client during the write.
                if self._camera_volume_control() != control:
                    return
                self._settled_volume = volume
                self._hardware_volume_active = error is None
                if error is None:
                    self._sync_camera_volume(confirmed_write=True)
                else:
                    _LOGGER.debug(
                        "Camera volume update failed on %s (%s); using software volume",
                        self.entity_id,
                        type(error).__name__,
                    )
        finally:
            del self._volume_requests[request]
            self._publish_volume()

    async def async_play_media(self, media_type: str, media_id: str, **kwargs) -> None:
        """Replace streaming music explicitly, or queue a finite clip."""
        if self._unloading:
            return
        if (
            media_type == "music"
            and kwargs.get("enqueue") == "replace"
            and not kwargs.get("announce")
            and urlsplit(media_id).scheme in ("http", "https")
        ):
            self._stop_music()
            music = self._music = _MusicPlayback()
            self._update_music()
            task = music.task = self.hass.async_create_background_task(
                self._play_http_stream(media_id, music), f"{self.entity_id} stream", eager_start=False
            )
            self._music_tasks.add(task)
            task.add_done_callback(self._music_tasks.discard)
            return

        self._pending_clips += 1
        self._update_music()
        try:
            async with self._lock:
                if self._unloading:
                    return
                cancel = self._cancel_playback = asyncio.Event()
                self._publish_playback_state()
                try:
                    media_bytes = await self._resolve_media_bytes(media_id)
                    if not cancel.is_set():
                        await self._play_bytes(media_bytes, cancel=cancel)
                finally:
                    self._cancel_playback = None
        finally:
            self._pending_clips -= 1
            self._update_music()

    def _update_music(self) -> None:
        if (music := self._music) is not None:
            if music.paused or self._pending_clips:
                music.ready.clear()
                self._interrupt_segment(music)
            else:
                music.ready.set()
        self._publish_playback_state()

    @staticmethod
    def _interrupt_segment(music: _MusicPlayback) -> None:
        if (segment := music.segment) is not None and not segment.done() and not segment.cancelling():
            segment.cancel()

    def _stop_music(self) -> None:
        music, self._music = self._music, None
        if music is None:
            return
        if music.segment is not None:
            self._interrupt_segment(music)
        elif music.task is not None and not music.task.done():
            music.task.cancel()

    def _publish_playback_state(self) -> None:
        music = self._music
        if music is not None and music.paused:
            state = MediaPlayerState.PAUSED
        elif self._cancel_playback is not None:
            state = MediaPlayerState.PLAYING
        elif music is None:
            state = MediaPlayerState.IDLE
        elif music.started:
            state = MediaPlayerState.PLAYING
        else:
            state = MediaPlayerState.BUFFERING
        if state != self._attr_state:
            self._attr_state = state
            self.async_write_ha_state()

    async def _play_http_stream(self, url: str, music: _MusicPlayback) -> None:
        from homeassistant.components.media_player import async_process_play_media_url

        try:
            await music.ready.wait()
            async with self._lock:
                bc, ability = await self._talk_connection()
            block_size = (ability.length_per_encoder // 2) + 4
            async with (
                stream_pcm(
                    self.hass,
                    async_process_play_media_url(self.hass, url),
                    sample_rate=ability.sample_rate,
                ) as pcm,
                aclosing(
                    stream_adpcm(
                        pcm,
                        full_block_size=block_size,
                        sample_rate=ability.sample_rate,
                        get_volume=self._software_volume,
                    )
                ) as blocks,
            ):
                # Shield the one in-flight read so a camera interruption preserves
                # the decoder and the next unsent block.
                pending: asyncio.Task[bytes | None] | None = None
                sent_audio = False
                sending_audio = False

                async def peek():
                    nonlocal pending
                    if pending is None:
                        pending = asyncio.create_task(anext(blocks, None))
                    return await asyncio.shield(pending)

                async def audio_blocks():
                    nonlocal sending_audio
                    sending_audio = False
                    if sent_audio:
                        warmup_blocks = (ability.sample_rate + 5 * ability.length_per_encoder - 1) // (
                            5 * ability.length_per_encoder
                        )
                        for _ in range(warmup_blocks):
                            yield bytes(block_size)
                    sending_audio = True
                    while (block := await peek()) is not None:
                        yield block

                def block_sent():
                    nonlocal pending, sent_audio
                    if sending_audio:
                        sent_audio = True
                        pending = None
                    music.started = True
                    self._publish_playback_state()

                async def play_segment():
                    if await peek() is None:
                        return
                    async with self._lock:
                        await talk_playback(
                            bc,
                            self._target.channel,
                            audio_blocks(),
                            ability,
                            block_align=block_size,
                            on_block_sent=block_sent,
                        )

                try:
                    while self._music is music:
                        await music.ready.wait()
                        if self._music is not music:
                            break
                        if not music.ready.is_set():
                            continue
                        music.segment = asyncio.create_task(play_segment())
                        try:
                            await music.segment
                            break
                        except asyncio.CancelledError:
                            if self._music is not music or asyncio.current_task().cancelling():
                                raise
                        finally:
                            music.segment = None
                    if self._music is not music:
                        raise asyncio.CancelledError
                finally:
                    if pending is not None:
                        pending.cancel()
                        await asyncio.gather(pending, return_exceptions=True)
        except Exception as err:
            # Request exceptions can include the stream URL and its credentials.
            _LOGGER.warning("Music stream failed on %s (%s)", self.entity_id, type(err).__name__)
        finally:
            if self._music is music:
                self._music = None
                self._publish_playback_state()

    async def async_media_stop(self) -> None:
        """Forget the music session and abort any currently playing clip."""
        self._stop_music()
        if self._cancel_playback is not None:
            self._cancel_playback.set()
        self._publish_playback_state()
        if self._music_tasks:
            await asyncio.shield(asyncio.gather(*self._music_tasks, return_exceptions=True))

    async def async_media_pause(self) -> None:
        """Release the camera while retaining the music decoder."""
        if (music := self._music) is None:
            await self.async_media_stop()
            return
        segment = music.segment
        music.paused = True
        music.started = False
        self._update_music()
        if segment is not None:
            await asyncio.shield(asyncio.gather(segment, return_exceptions=True))

    async def async_media_play(self) -> None:
        """Continue a paused music session, if any."""
        if (music := self._music) is not None and music.paused:
            music.paused = False
            self._update_music()

    async def async_media_play_pause(self) -> None:
        if (music := self._music) is not None and not music.paused:
            await self.async_media_pause()
        else:
            await super().async_media_play_pause()

    async def _resolve_media_bytes(self, media_id: str) -> bytes:
        """Resolve media and read local files directly when HA provides a path."""
        from homeassistant.components.media_player import async_process_play_media_url
        from homeassistant.components.media_source import async_resolve_media, is_media_source_id

        if is_media_source_id(media_id):
            media = await async_resolve_media(self.hass, media_id, self.entity_id)
            if (path := getattr(media, "path", None)) is not None:
                return await self.hass.async_add_executor_job(path.read_bytes)
            media_id = media.url

        return await fetch_bytes(self.hass, async_process_play_media_url(self.hass, media_id))

    def _get_talk_host(self):
        """Return the persistent Host used for all talk sessions."""
        if self._talk_host is None:
            from homeassistant.helpers.aiohttp_client import async_get_clientsession
            from reolink_aio.api import Host

            self._talk_host = Host(
                host=self._target.host,
                username=self._target.username,
                password=self._target.password,
                port=self._target.http_port,
                use_https=self._target.use_https,
                bc_port=self._target.port,
                aiohttp_get_session_callback=lambda: async_get_clientsession(self.hass),
            )
        return self._talk_host

    def _software_volume(self) -> float:
        if self._hardware_volume_active or self._attr_volume_level is None:
            return 1.0
        return float(self._attr_volume_level)

    async def _play_bytes(
        self,
        media_bytes: bytes,
        *,
        cancel: asyncio.Event | None = None,
    ) -> None:
        # Size only — media URLs can embed auth tokens, never log them.
        _LOGGER.debug("Media resolved: %d bytes", len(media_bytes))

        bc, ability = await self._talk_connection()

        # 2) Transcode input -> PCM -> DVI-4 ADPCM blocks.
        #
        # Neolink expects ADPCM in "DVI-4" block layout with:
        # full_block_size = (lengthPerEncoder / 2) + 4
        #
        # This is NOT the same as WAV ADPCM block_align.
        full_block_size = (int(ability.length_per_encoder) // 2) + 4
        pcm = await ffmpeg_to_pcm_s16le(
            media_bytes,
            sample_rate=ability.sample_rate,
            volume=self._software_volume(),
        )
        _LOGGER.debug(
            "ffmpeg -> PCM s16le ok: %d bytes (sample_rate=%d)",
            len(pcm),
            ability.sample_rate,
        )
        if pcm:
            # The first audio packets warm up the speaker before audible samples arrive.
            silence_samples = ability.sample_rate * 200 // 1000
            pcm = bytes(silence_samples * 2) + pcm
        adpcm_bytes = ima_adpcm_encode_dvi_blocks(pcm, full_block_size=full_block_size)
        _LOGGER.debug(
            "ADPCM encode ok: %d bytes, full_block_size=%d, %d blocks",
            len(adpcm_bytes),
            full_block_size,
            len(adpcm_bytes) // full_block_size if full_block_size else 0,
        )

        if cancel is not None and cancel.is_set():
            return

        # 3) Send over Baichuan talk (cmd 201/202/11)
        await talk_playback(
            bc,
            self._target.channel,
            adpcm_bytes,
            ability,
            block_align=full_block_size,
            cancel=cancel,
        )

    async def _talk_connection(self):
        # The Host is pre-warmed by _probe_ability() during entity setup and
        # deliberately stays connected between announcements. A short local
        # sound must not pay a full Baichuan login/connection round-trip.
        bc = self._get_talk_host().baichuan
        await bc.login()
        ability = await self._probe_ability()
        if ability.audio_type.lower() != "adpcm":
            raise RuntimeError(f"Unsupported Reolink talk audioType={ability.audio_type}")
        return bc, ability

    async def _probe_ability(self, *, timeout_s: float = 5.0):
        # Cache within the entity instance to avoid extra round-trips.
        if self._last_ability is not None:
            return self._last_ability

        bc = self._get_talk_host().baichuan
        async with asyncio.timeout(timeout_s):
            await bc.login()
            ability_xml = await bc.send(cmd_id=10, channel=self._target.channel)
        ability = parse_talk_ability(ability_xml)
        self._last_ability = ability

        if ability.audio_type.lower() != "adpcm":
            # Explicitly unsupported.
            self._attr_available = False
            self.async_write_ha_state()
        return ability
