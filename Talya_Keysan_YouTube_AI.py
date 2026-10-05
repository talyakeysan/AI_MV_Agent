#!/usr/bin/env python3
"""YouTube song URL to debut-album lyric metrics and an embedding hash.

The pipeline uses only Apify (three allowed actors) and OpenRouter, then
embeds the comma-separated token counts locally with nomic-embed-text-v1.5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

APIFY_YOUTUBE_ACTOR = "streamers/youtube-scraper"
APIFY_SEARCH_ACTOR = "apify/google-search-scraper"
APIFY_WEB_ACTOR = "apify/web-scraper"
ALLOWED_ACTORS = frozenset(
    {APIFY_YOUTUBE_ACTOR, APIFY_SEARCH_ACTOR, APIFY_WEB_ACTOR}
)

DEFAULT_MODEL = "openai/gpt-5.2"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
TEMPERATURE = 0
LLM_SEED = 42
JSON_ATTEMPTS = 3
MAX_ATTEMPTS = 3
HTTP_TIMEOUT_SECS = 120
ACTOR_TIMEOUT_SECS = 900

EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"
# Nomic's task prefixes (search_document:, search_query:, clustering:) specialize
# the vector for retrieval. This input is the raw comma-separated token-count
# string from step 6, not a document or a query, so the prefix stays empty.
# A prefix would change the 768-vector and therefore the step-8 MD5.
EMBED_PREFIX = ""
EMBED_DIM = 768
TIKTOKEN_ENCODING = "cl100k_base"
PROMPT_VERSION = "2"

logger = logging.getLogger("youtube_ai")


class PipelineError(Exception):
    """Failure that is printed to stderr. The process exits with code 1."""


class InvalidModelOutput(PipelineError):
    """LLM output that failed schema checks and may be retried."""


@dataclass(frozen=True)
class Config:
    """Runtime settings loaded from the environment."""

    apify_api_key: str
    openrouter_api_key: str
    model: str
    refresh_cache: bool
    cache_dir: Path


# ---------------------------------------------------------------------------
# Logging, cache, URL validation
# ---------------------------------------------------------------------------


def configure_logging() -> None:
    """Send progress logs to the current stderr stream."""
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def validate_youtube_url(url: str) -> str:
    """Accept watch?v= and youtu.be links and return a canonical watch URL."""
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise PipelineError(
            "Invalid YouTube URL. Expected an http(s) watch?v= or youtu.be link."
        )
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    video_id = ""
    if host in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
        if parsed.path == "/watch":
            video_id = (parse_qs(parsed.query).get("v") or [""])[0]
    elif host in {"youtu.be", "www.youtu.be"}:
        video_id = parsed.path.strip("/").split("/")[0]
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise PipelineError(
            "Invalid YouTube URL. Expected a watch?v= or youtu.be link "
            "with an 11-character video id."
        )
    return f"https://www.youtube.com/watch?v={video_id}"


def load_config(refresh: bool = False) -> Config:
    """Load API keys from the environment and .env. Missing keys are fatal."""
    from dotenv import load_dotenv

    load_dotenv()
    apify_key = os.getenv("APIFY_API_KEY", "").strip()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not apify_key:
        raise PipelineError("APIFY_API_KEY is missing. Add it to the .env file.")
    if not openrouter_key:
        raise PipelineError(
            "OPENROUTER_API_KEY is missing. Add it to the .env file."
        )
    model = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    env_refresh = os.getenv("REFRESH_CACHE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    cache_dir = Path(os.getenv("YOUTUBE_AI_CACHE_DIR", ".cache"))
    return Config(
        apify_api_key=apify_key,
        openrouter_api_key=openrouter_key,
        model=model,
        refresh_cache=refresh or env_refresh,
        cache_dir=cache_dir,
    )


def _cache_path(cache_dir: Path, namespace: str, material: str) -> Path:
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return cache_dir / namespace / f"{digest}.json"


def cache_read(
    cache_dir: Path, namespace: str, material: str, refresh: bool
) -> Any | None:
    """Return a cached JSON value, or None when the cache is bypassed or missing."""
    if refresh:
        return None
    path = _cache_path(cache_dir, namespace, material)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring unreadable cache file %s: %s", path, exc)
        return None


def cache_write(cache_dir: Path, namespace: str, material: str, payload: Any) -> None:
    """Atomically store a JSON-serializable payload."""
    path = _cache_path(cache_dir, namespace, material)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


# ---------------------------------------------------------------------------
# Artist name cleaning
# ---------------------------------------------------------------------------

_SUFFIX_PATTERNS = (
    re.compile(r"\s*-\s*topic$", re.IGNORECASE),
    re.compile(r"vevo$", re.IGNORECASE),
    re.compile(r"\s*-\s*official(?:\s+artist\s+channel)?$", re.IGNORECASE),
    re.compile(r"\s+official(?:\s+artist\s+channel)?$", re.IGNORECASE),
)
_LABEL_TOKENS = frozenset(
    {
        "topic",
        "vevo",
        "official",
        "music",
        "records",
        "record",
        "label",
        "various",
        "artists",
        "channel",
    }
)
_STOP_TOKENS = frozenset({"a", "an", "the", "of", "and"})


def _ascii_fold(text: str) -> str:
    """Fold accents and punctuation consistently with common Genius slugs."""
    normalized = unicodedata.normalize("NFKD", text or "")
    without_marks = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    without_apostrophes = re.sub(r"[’'`]", "", without_marks)
    return without_apostrophes.replace("&", " and ")


def _tokens(text: str) -> list[str]:
    folded = _ascii_fold(text).lower()
    return [part for part in re.sub(r"[^a-z0-9]+", " ", folded).split() if part]


def clean_artist_name(channel_name: str) -> str:
    """Strip VEVO, Topic, and Official suffixes. The result may still be empty."""
    name = re.sub(r"\s+", " ", (channel_name or "").strip())
    changed = True
    while changed and name:
        changed = False
        for pattern in _SUFFIX_PATTERNS:
            updated = re.sub(r"\s+", " ", pattern.sub("", name).strip())
            if updated != name:
                name = updated
                changed = True
                break
    return name.strip(" -")


def artist_name_is_ambiguous(cleaned: str, title: str) -> bool:
    """Decide whether the channel name still needs an LLM to name the singer."""
    if not cleaned or len(cleaned) < 2:
        return True
    tokens = _tokens(cleaned)
    if not tokens or any(token in {"topic", "vevo", "official"} for token in tokens):
        return True
    if set(tokens) <= _LABEL_TOKENS:
        return True
    if tokens[-1] in {"record", "records", "label", "music"}:
        return True
    for separator in (" - ", " – ", " — "):
        if separator in (title or ""):
            leading = title.split(separator, 1)[0]
            lead_tokens = set(_tokens(leading))
            if lead_tokens and set(tokens).isdisjoint(lead_tokens):
                return True
            break
    return False


def validate_artist_payload(data: Any) -> dict[str, str]:
    """Require a JSON object with a non-empty artist string."""
    if not isinstance(data, dict):
        raise InvalidModelOutput("Artist response is not a JSON object.")
    artist = data.get("artist")
    if not isinstance(artist, str) or not artist.strip():
        raise InvalidModelOutput("Artist response field 'artist' must be a non-empty string.")
    return {"artist": artist.strip()}


def validate_album_payload(data: Any) -> dict[str, Any]:
    """Require artist, album_name, and a non-empty list of track titles."""
    if not isinstance(data, dict):
        raise InvalidModelOutput("Album response is not a JSON object.")
    artist = data.get("artist")
    album_name = data.get("album_name")
    tracks = data.get("tracks")
    if not isinstance(artist, str) or not artist.strip():
        raise InvalidModelOutput("Album response field 'artist' must be a non-empty string.")
    if not isinstance(album_name, str) or not album_name.strip():
        raise InvalidModelOutput(
            "Album response field 'album_name' must be a non-empty string."
        )
    if not isinstance(tracks, list) or not tracks:
        raise InvalidModelOutput("Album response field 'tracks' must be a non-empty list.")
    cleaned_tracks: list[str] = []
    for index, track in enumerate(tracks):
        if not isinstance(track, str) or not track.strip():
            raise InvalidModelOutput(
                f"Album track at index {index} must be a non-empty string."
            )
        cleaned_tracks.append(track.strip())
    if len(set(cleaned_tracks)) != len(cleaned_tracks):
        raise InvalidModelOutput("Album tracks must not contain duplicate titles.")
    return {
        "artist": artist.strip(),
        "album_name": album_name.strip(),
        "tracks": cleaned_tracks,
    }


# ---------------------------------------------------------------------------
# Genius URL selection and lyric normalization
# ---------------------------------------------------------------------------


def canonical_url(url: str) -> str:
    """Normalize a URL so search results and page results can be joined."""
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/")
    return f"https://{host}{path}"


def _genius_slug_part(text: str) -> str:
    part = re.sub(r"[^A-Za-z0-9]+", "-", _ascii_fold(text).strip())
    return re.sub(r"-+", "-", part).strip("-")


def fallback_genius_url(artist: str, track: str) -> str:
    """Build the canonical Genius lyrics URL when search omits the studio page."""
    return (
        f"https://genius.com/{_genius_slug_part(artist)}-"
        f"{_genius_slug_part(track)}-lyrics"
    )


def _genius_lyrics_segment(url: str) -> str | None:
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host != "genius.com" and not host.endswith(".genius.com"):
        return None
    path = parsed.path.strip("/")
    lowered = path.lower()
    if (
        lowered.startswith("artists/")
        or lowered.startswith("albums/")
        or lowered.startswith("songs")
        or "annotation" in lowered
    ):
        return None
    segment = path.split("/")[-1] if path else ""
    if not segment.lower().endswith("-lyrics"):
        return None
    if segment.lower().startswith("genius-"):
        return None
    return segment[: -len("-lyrics")]


def genius_url_matches(url: str, artist: str, track: str) -> bool:
    """True when the URL is a Genius lyric page for this artist and track."""
    slug = _genius_lyrics_segment(url)
    if not slug:
        return False
    slug_tokens = _tokens(slug.replace("-", " "))
    artist_tokens = _tokens(artist)
    track_tokens = _tokens(track)
    if not slug_tokens or not artist_tokens or not track_tokens:
        return False
    significant_artist = [token for token in artist_tokens if token not in _STOP_TOKENS]
    significant_track = [token for token in track_tokens if token not in _STOP_TOKENS]
    if not significant_artist:
        significant_artist = artist_tokens
    if not significant_track:
        significant_track = track_tokens
    slug_compact = "".join(slug_tokens)
    track_covered = all(token in slug_tokens for token in significant_track) or (
        "".join(significant_track) in slug_compact
    )
    artist_covered = any(token in slug_tokens for token in significant_artist) or (
        "".join(significant_artist) in slug_compact
    )
    if not track_covered or not artist_covered:
        return False
    allowed = set(artist_tokens) | set(track_tokens) | set(_STOP_TOKENS)
    return all(token in allowed for token in slug_tokens)


def _genius_url_rank(url: str, artist: str, track: str) -> tuple[int, int, str]:
    """Prefer exact studio slugs over longer variant pages."""
    slug = _genius_lyrics_segment(url) or ""
    ideal = f"{_genius_slug_part(artist)}-{_genius_slug_part(track)}".lower()
    slug_lower = slug.lower()
    if slug_lower == ideal:
        edition_penalty = 0
    elif slug_lower.startswith(f"{ideal}-"):
        edition_penalty = 1
    else:
        edition_penalty = 2
    return (edition_penalty, len(slug.split("-")), url)


def pick_genius_url(urls: list[str], artist: str, track: str) -> str | None:
    """Return the best URL whose slug matches the artist and track."""
    candidates = [url for url in urls if genius_url_matches(url, artist, track)]
    if not candidates:
        return None
    return min(candidates, key=lambda url: _genius_url_rank(url, artist, track))


def resolve_genius_url(
    urls: list[str], artist: str, track: str, *, allow_fallback: bool = True
) -> str | None:
    """Pick a search result or fall back to the canonical Genius slug."""
    chosen = pick_genius_url(urls, artist, track)
    if chosen or not allow_fallback:
        return chosen
    return fallback_genius_url(artist, track)


def primary_genius_query(artist: str, track: str) -> str:
    """Quoted site query used on the first Genius search."""
    return (
        f'site:genius.com "{_query_phrase(artist)}" "{_query_phrase(track)}" lyrics'
    )


def alternate_genius_query(artist: str, track: str) -> str:
    """Unquoted site query used once when the first search misses."""
    return f"site:genius.com {_query_phrase(artist)} {_query_phrase(track)} lyrics"


def _query_phrase(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace('"', " ")).strip()


_CONTRIBUTORS_RE = re.compile(r"^\d+\s+contributors?$", re.IGNORECASE)


def normalize_lyrics(raw: str, track: str | None = None) -> str:
    """Convert newlines to \\n, drop a leading Genius header, and strip ends."""
    text = (raw or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    title_line = f"{track} lyrics".lower() if track else None
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped == "":
            index += 1
            continue
        lowered = stripped.lower()
        if (
            _CONTRIBUTORS_RE.match(stripped)
            or lowered in {"translation", "translations", "lyrics"}
            or (title_line is not None and lowered == title_line)
            or (
                stripped.endswith(" Lyrics")
                and not stripped.startswith("[")
                and len(stripped.split()) <= 8
            )
        ):
            index += 1
            continue
        break
    return "\n".join(lines[index:]).strip()


def _search_query_text(item: dict[str, Any]) -> str:
    search_query = item.get("searchQuery")
    if isinstance(search_query, dict):
        for key in ("term", "query"):
            if search_query.get(key):
                return str(search_query[key])
    if isinstance(search_query, str):
        return search_query
    for key in ("query", "term"):
        if item.get(key):
            return str(item[key])
    for key in ("url", "searchUrl", "loadedUrl"):
        value = item.get(key)
        if isinstance(value, str) and "q=" in value:
            return (parse_qs(urlparse(value).query).get("q") or [""])[0]
    return ""


def _normalize_query(query: str) -> str:
    return re.sub(r"\s+", " ", query).strip().lower()


def iter_organic_results(items: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Pair each organic result URL with the query that produced it."""
    pairs: list[tuple[str, str]] = []
    for item in items:
        query = _search_query_text(item)
        organic = item.get("organicResults")
        if isinstance(organic, list):
            for result in organic:
                if not isinstance(result, dict):
                    continue
                url = result.get("url") or result.get("link")
                if isinstance(url, str) and url.strip():
                    pairs.append((query, url.strip()))
            continue
        url = item.get("url") or item.get("link")
        if isinstance(url, str) and "genius.com" in url.lower():
            pairs.append((query, url.strip()))
    return pairs


def match_search_results(
    artist: str,
    query_by_track: dict[str, str],
    items: list[dict[str, Any]],
) -> dict[str, str]:
    """Choose one Genius URL per track from search rows, keyed by the query text."""
    grouped: dict[str, list[str]] = {}
    unscoped: list[str] = []
    for query, url in iter_organic_results(items):
        if query:
            grouped.setdefault(_normalize_query(query), []).append(url)
        else:
            unscoped.append(url)
    chosen: dict[str, str] = {}
    for track, query in query_by_track.items():
        candidates = list(grouped.get(_normalize_query(query), []))
        if not candidates:
            track_norm = _normalize_query(track)
            artist_norm = _normalize_query(artist)
            for key, urls in grouped.items():
                if track_norm in key and artist_norm in key:
                    candidates.extend(urls)
        if not candidates:
            candidates = list(unscoped)
        match = resolve_genius_url(candidates, artist, track)
        if match:
            chosen[track] = match
    return chosen


def index_lyrics_by_url(items: list[dict[str, Any]]) -> dict[str, str]:
    """Map page-function results by requested URL and final URL."""
    indexed: dict[str, str] = {}
    for item in items:
        lyrics = item.get("lyrics")
        if not isinstance(lyrics, str):
            continue
        candidates = [
            item.get("url"),
            item.get("loadedUrl"),
            item.get("#url"),
            item.get("requestedUrl"),
        ]
        user_data = item.get("userData")
        if isinstance(user_data, dict):
            candidates.append(user_data.get("requestedUrl"))
        for candidate in candidates:
            if isinstance(candidate, str) and candidate.strip():
                indexed[canonical_url(candidate)] = lyrics
    return indexed


def lookup_lyrics(
    lyrics_by_url: dict[str, str], requested_url: str, artist: str, track: str
) -> str | None:
    """Find lyrics for the URL we asked to scrape, then by a unique slug match."""
    direct = lyrics_by_url.get(canonical_url(requested_url))
    if isinstance(direct, str):
        return direct
    matches = [
        lyrics
        for url, lyrics in lyrics_by_url.items()
        if genius_url_matches(url, artist, track)
    ]
    if len(matches) == 1:
        return matches[0]
    return None


LYRICS_PAGE_FUNCTION = """
async function pageFunction(context) {
    try {
        await context.waitFor('[data-lyrics-container="true"]', { timeoutMillis: 45000 });
    } catch (e) {
        // Genius may still render lyrics after a slow proxy load.
    }
    const $ = context.jQuery;
    const parts = [];
    $('[data-lyrics-container="true"]').each(function () {
        const clone = $(this).clone();
        clone.find('[data-exclude-from-selection="true"]').remove();
        clone.find('br').replaceWith('\\n');
        parts.push(clone.text());
    });
    const requestedUrl = (context.request.userData && context.request.userData.requestedUrl)
        || context.request.url;
    return {
        url: context.request.url,
        requestedUrl: requestedUrl,
        lyrics: parts.join('\\n'),
    };
}
""".strip()


def youtube_actor_input(url: str) -> dict[str, Any]:
    """One video, no subtitles, comments, or AI summaries."""
    return {
        "startUrls": [{"url": url}],
        "maxResults": 1,
        "maxResultsShorts": 0,
        "maxResultStreams": 0,
        "transcriptionAndSubtitle": "NONE",
        "aiVideoDescription": False,
        "aiVideoSummary": False,
    }


def google_actor_input(queries: list[str]) -> dict[str, Any]:
    """One page of results for every track query in a single run."""
    return {
        "queries": "\n".join(queries),
        "maxPagesPerQuery": 1,
        "resultsPerPage": 10,
        "mobileResults": False,
        "languageCode": "en",
        "countryCode": "us",
        "saveHtml": False,
        "saveHtmlToKeyValueStore": False,
    }


def web_actor_input(urls: list[str]) -> dict[str, Any]:
    """Scrape only the given Genius URLs and return lyric containers."""
    return {
        "runMode": "PRODUCTION",
        "startUrls": [
            {"url": url, "userData": {"requestedUrl": url}} for url in urls
        ],
        "linkSelector": "",
        "globs": [],
        "pseudoUrls": [],
        "pageFunction": LYRICS_PAGE_FUNCTION,
        "injectJQuery": True,
        "proxyConfiguration": {
            "useApifyProxy": True,
            "apifyProxyGroups": ["RESIDENTIAL"],
        },
        "proxyRotation": "RECOMMENDED",
        "respectRobotsTxtFile": False,
        "maxRequestRetries": 3,
        "maxPagesPerCrawl": max(len(urls), 1),
        "maxCrawlingDepth": 1,
        "maxConcurrency": 2,
        "pageLoadTimeoutSecs": 90,
        "pageFunctionTimeoutSecs": 90,
        "waitUntil": ["networkidle2"],
        "downloadMedia": False,
        "downloadCss": False,
        "closeCookieModals": True,
        "maxScrollHeightPixels": 0,
    }


def _video_id_from_item(item: dict[str, Any]) -> str:
    for key in ("id", "videoId"):
        value = item.get(key)
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
            return value
    for key in ("url", "videoUrl"):
        value = item.get(key)
        if not isinstance(value, str):
            continue
        try:
            return validate_youtube_url(value).rsplit("v=", 1)[-1]
        except PipelineError:
            continue
    return ""


def _channel_and_title(item: dict[str, Any]) -> tuple[str, str]:
    channel = item.get("channelName") or item.get("channelTitle") or ""
    if not channel and isinstance(item.get("channel"), dict):
        channel = item["channel"].get("name") or ""
    title = item.get("title") or ""
    return str(channel).strip(), str(title).strip()


def select_youtube_item(items: list[dict[str, Any]], url: str) -> dict[str, Any]:
    """Pick the dataset row for this video id, not whichever row arrived first."""
    video_id = validate_youtube_url(url).rsplit("v=", 1)[-1]
    matches = [item for item in items if _video_id_from_item(item) == video_id]
    if matches:
        return matches[0]
    identified = [item for item in items if _video_id_from_item(item)]
    if not identified and len(items) == 1:
        return items[0]
    raise PipelineError(
        f"YouTube scraper did not return a result for video {video_id}."
    )


# ---------------------------------------------------------------------------
# Network clients
# ---------------------------------------------------------------------------


def _run_value(run: Any, name: str, alias: str | None = None) -> Any:
    """Read a field from an Apify run model or a plain dict."""
    if run is None:
        return None
    if isinstance(run, dict):
        value = run.get(name)
        if value is None and alias:
            value = run.get(alias)
    else:
        value = getattr(run, name, None)
        if value is None and alias:
            value = getattr(run, alias, None)
    return getattr(value, "value", value)


def _apify_web_run_failed_entirely(items: list[dict[str, Any]]) -> bool:
    """True when Genius blocked every page (403 rows only)."""
    if not items:
        return True
    successes = [item for item in items if not item.get("#error")]
    return not successes


def _apify_should_cache(actor: str, items: list[dict[str, Any]]) -> bool:
    """Skip caching blocked runs or lyric pages that returned empty containers."""
    if not items:
        return False
    if actor != APIFY_WEB_ACTOR:
        return True
    if _apify_web_run_failed_entirely(items):
        return False
    return any(
        isinstance(item.get("lyrics"), str) and item.get("lyrics", "").strip()
        for item in items
        if not item.get("#error")
    )


def execute_actor(
    token: str, actor: str, run_input: dict[str, Any]
) -> list[dict[str, Any]]:
    """Run one allowed Apify actor and return its dataset items."""
    if actor not in ALLOWED_ACTORS:
        raise PipelineError(f"Apify actor is not allowed: {actor}")
    from apify_client import ApifyClient

    client = ApifyClient(token)
    run = client.actor(actor).call(
        run_input=run_input,
        run_timeout=timedelta(seconds=ACTOR_TIMEOUT_SECS),
        wait_duration=timedelta(seconds=ACTOR_TIMEOUT_SECS),
        timeout=timedelta(seconds=HTTP_TIMEOUT_SECS),
        logger=None,
    )
    status = _run_value(run, "status")
    if not run or status != "SUCCEEDED":
        raise RuntimeError(f"{actor} finished with status {status}")
    dataset_id = _run_value(run, "default_dataset_id", "defaultDatasetId")
    if not dataset_id:
        raise RuntimeError(f"{actor} did not return a dataset id")
    items: list[dict[str, Any]] = []
    for item in client.dataset(dataset_id).iterate_items():
        if isinstance(item, dict):
            items.append(item)
    return items


def run_actor(
    config: Config,
    actor: str,
    run_input: dict[str, Any],
    sleeper: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Run an actor with a disk cache and fixed exponential backoff."""
    if actor not in ALLOWED_ACTORS:
        raise PipelineError(f"Apify actor is not allowed: {actor}")
    material = json.dumps(
        {"actor": actor, "input": run_input}, sort_keys=True, ensure_ascii=False
    )
    cached = cache_read(config.cache_dir, "apify", material, config.refresh_cache)
    if isinstance(cached, list):
        logger.info("Using cached result for %s", actor)
        return [item for item in cached if isinstance(item, dict)]
    delay = 1.0
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            items = execute_actor(config.apify_api_key, actor, run_input)
        except PipelineError:
            raise
        except Exception as exc:
            last_error = exc
            logger.warning("%s attempt %s failed: %s", actor, attempt, exc)
            if attempt == MAX_ATTEMPTS:
                break
            sleeper(delay)
            delay *= 2
            continue
        if actor == APIFY_WEB_ACTOR and _apify_web_run_failed_entirely(items):
            last_error = RuntimeError(
                f"{actor} returned only blocked-page errors (403) for every URL."
            )
            logger.warning("%s attempt %s blocked on all pages", actor, attempt)
            if attempt == MAX_ATTEMPTS:
                break
            sleeper(delay)
            delay *= 2
            continue
        if _apify_should_cache(actor, items):
            try:
                cache_write(config.cache_dir, "apify", material, items)
            except (TypeError, ValueError) as exc:
                logger.warning("Could not cache %s result: %s", actor, exc)
        return items
    raise PipelineError(
        f"Apify actor {actor} failed after {MAX_ATTEMPTS} attempts: {last_error}"
    )


def http_post(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
) -> tuple[int, str]:
    """POST JSON and return the status code and response text."""
    import requests

    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    return response.status_code, response.text


def _auth_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _drop_rejected_field(body: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """Drop one unsupported OpenRouter field and retry.

    Some models (including certain reasoning endpoints) reject ``seed``,
    ``temperature``, or ``response_format``. We still *send* temperature 0 and
    seed 42 on the first attempt for determinism; if the API returns HTTP 400
    naming that field, we remove only that field and retry instead of failing
    the whole pipeline after three identical attempts.
    """
    lowered = body.lower()
    for field in ("seed", "temperature", "response_format"):
        if field in lowered and field in payload:
            updated = dict(payload)
            updated.pop(field)
            return updated
    return None


def message_text(body: dict[str, Any]) -> str:
    """Read the assistant text from a chat-completions body."""
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise InvalidModelOutput("OpenRouter response is missing choices.")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise InvalidModelOutput("OpenRouter response is missing a message.")
    content = message.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise InvalidModelOutput("OpenRouter message content is empty.")
    return content


def parse_json_object(text: str) -> Any:
    """Parse a JSON object, including one wrapped in a markdown fence."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, count=1, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def post_openrouter(
    config: Config,
    messages: list[dict[str, str]],
    sleeper: Callable[[float], None] = time.sleep,
) -> str:
    """Call OpenRouter and return the assistant text.

    Requests start with temperature 0, seed 42, and JSON response_format.
    Unsupported fields are dropped one at a time on HTTP 400.
    """
    payload: dict[str, Any] = {
        "model": config.model,
        "temperature": TEMPERATURE,
        "seed": LLM_SEED,
        "response_format": {"type": "json_object"},
        "messages": messages,
    }
    delay = 1.0
    last_error = "no response"
    attempt = 1
    while attempt <= MAX_ATTEMPTS:
        try:
            status, text = http_post(
                OPENROUTER_URL,
                _auth_headers(config.openrouter_api_key),
                payload,
                HTTP_TIMEOUT_SECS,
            )
        except Exception as exc:
            last_error = str(exc)
            logger.warning("OpenRouter attempt %s failed: %s", attempt, exc)
            if attempt == MAX_ATTEMPTS:
                break
            sleeper(delay)
            delay *= 2
            attempt += 1
            continue
        if status == 400:
            reduced = _drop_rejected_field(text, payload)
            if reduced is not None:
                logger.info(
                    "OpenRouter rejected an unsupported field; retrying without it."
                )
                payload = reduced
                continue
        if 200 <= status < 300:
            try:
                body = json.loads(text)
                return message_text(body)
            except (json.JSONDecodeError, InvalidModelOutput) as exc:
                last_error = str(exc)
        else:
            last_error = f"HTTP {status}: {text[:500]}"
        logger.warning("OpenRouter attempt %s failed: %s", attempt, last_error)
        if attempt == MAX_ATTEMPTS:
            break
        sleeper(delay)
        delay *= 2
        attempt += 1
    raise PipelineError(
        f"OpenRouter request failed after {MAX_ATTEMPTS} attempts: {last_error}"
    )


def request_json(
    config: Config,
    messages: list[dict[str, str]],
    cache_material: str,
    validator: Callable[[Any], dict[str, Any]],
) -> dict[str, Any]:
    """Validate JSON from the LLM, retry up to three times, and cache success."""
    cached = cache_read(config.cache_dir, "llm", cache_material, config.refresh_cache)
    if isinstance(cached, dict):
        try:
            validated = validator(cached)
            logger.info("Using cached LLM response")
            return validated
        except InvalidModelOutput:
            logger.warning("Cached LLM payload failed validation and will be refreshed")
    last_error: Exception | None = None
    for attempt in range(1, JSON_ATTEMPTS + 1):
        try:
            content = post_openrouter(config, messages)
            validated = validator(parse_json_object(content))
        except (json.JSONDecodeError, InvalidModelOutput) as exc:
            last_error = exc
            logger.warning("Invalid LLM JSON attempt %s: %s", attempt, exc)
            continue
        cache_write(config.cache_dir, "llm", cache_material, validated)
        return validated
    raise PipelineError(
        f"LLM returned invalid JSON after {JSON_ATTEMPTS} attempts: {last_error}"
    )


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------


def resolve_artist_with_llm(channel_name: str, title: str, config: Config) -> str:
    """Ask the LLM for a canonical singer name when the channel is ambiguous."""
    messages = [
        {
            "role": "system",
            "content": (
                'Reply with a JSON object only: {"artist": "<canonical singer or band name>"}. '
                "The artist value must be a non-empty string. Ignore channel suffixes such as "
                "VEVO, Topic, and Official."
            ),
        },
        {
            "role": "user",
            "content": f"Channel name: {channel_name}\nVideo title: {title}",
        },
    ]
    material = json.dumps(
        {
            "kind": "artist",
            "version": PROMPT_VERSION,
            "model": config.model,
            "channel": channel_name,
            "title": title,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    payload = request_json(config, messages, material, validate_artist_payload)
    return str(payload["artist"])


def step_extract_artist(url: str, config: Config) -> str:
    """Step 1. Read the channel and title, then clean or resolve the artist."""
    logger.info("Step 1: extracting artist from %s", url)
    items = run_actor(config, APIFY_YOUTUBE_ACTOR, youtube_actor_input(url))
    if not items:
        raise PipelineError("YouTube scraper returned no items for the URL.")
    item = select_youtube_item(items, url)
    channel_name, title = _channel_and_title(item)
    if not channel_name or not title:
        raise PipelineError(
            "YouTube scraper result is missing the channel name or the video title."
        )
    cleaned = clean_artist_name(channel_name)
    if artist_name_is_ambiguous(cleaned, title):
        logger.info("Channel name %r is ambiguous; asking the LLM", channel_name)
        artist = resolve_artist_with_llm(channel_name, title, config)
    else:
        artist = cleaned
    if not artist.strip():
        raise PipelineError("Artist name is empty after cleaning.")
    logger.info("Artist: %s", artist)
    return artist


def step_fetch_debut_album(artist: str, config: Config) -> dict[str, Any]:
    """Step 2. Ask for the debut studio album in original release order."""
    logger.info("Step 2: fetching debut album for %s", artist)
    messages = [
        {
            "role": "system",
            "content": (
                "You identify a recording artist's debut studio album. Reply with a JSON "
                "object only, using exactly these keys: artist (string), album_name (string), "
                "tracks (array of strings). tracks must list only the standard original edition "
                "in original release order. Exclude deluxe editions, bonus tracks, remaster-only "
                "extras, anniversary extras, later reissues, and any song that was not on the "
                "original vinyl/cassette/CD release. Do not invent tracks. Use the song titles "
                "as they appear on Genius."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Artist: {artist}\nReturn that artist's debut studio album."
            ),
        },
    ]
    material = json.dumps(
        {
            "kind": "album",
            "version": PROMPT_VERSION,
            "model": config.model,
            "artist": artist,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    album = request_json(config, messages, material, validate_album_payload)
    logger.info(
        "Album: %s (%s tracks)", album["album_name"], len(album["tracks"])
    )
    return album


def step_fetch_lyrics(
    artist: str, tracks: list[str], config: Config
) -> list[str]:
    """Step 3. Search Genius, scrape lyric containers, and map them back by URL."""
    if not tracks:
        raise PipelineError("The album has no tracks to look up.")
    logger.info("Step 3: fetching lyrics for %s", ", ".join(tracks))
    resolved: dict[str, str] = {}
    pending = list(tracks)
    query_builders = (primary_genius_query, alternate_genius_query)
    for attempt, build_query in enumerate(query_builders, start=1):
        if not pending:
            break
        if attempt == 2:
            logger.warning("Retrying lyrics for: %s", ", ".join(pending))
        query_by_track = {track: build_query(artist, track) for track in pending}
        search_items = run_actor(
            config,
            APIFY_SEARCH_ACTOR,
            google_actor_input(list(query_by_track.values())),
        )
        urls = match_search_results(artist, query_by_track, search_items)
        for track in pending:
            if track not in urls:
                urls[track] = fallback_genius_url(artist, track)
                logger.info("Using fallback Genius URL for %s", track)
        lyrics_by_url: dict[str, str] = {}
        if urls:
            page_items = run_actor(
                config,
                APIFY_WEB_ACTOR,
                web_actor_input([urls[track] for track in pending if track in urls]),
            )
            lyrics_by_url = index_lyrics_by_url(page_items)
        still_pending: list[str] = []
        for track in pending:
            url = urls.get(track)
            raw = lookup_lyrics(lyrics_by_url, url, artist, track) if url else None
            lyrics = normalize_lyrics(raw, track) if isinstance(raw, str) else ""
            if lyrics:
                resolved[track] = lyrics
                logger.info("Lyrics matched %s -> %s", track, url)
            else:
                still_pending.append(track)
        pending = still_pending
    if pending:
        names = ", ".join(f'"{track}"' for track in pending)
        raise PipelineError(f"Could not retrieve lyrics for {names}.")
    return [resolved[track] for track in tracks]


def _encoding() -> Any:
    import tiktoken

    return tiktoken.get_encoding(TIKTOKEN_ENCODING)


def compute_song_metrics(lyrics: str) -> dict[str, Any]:
    """Step 4 metrics for one lyric string, using cl100k_base."""
    text = lyrics or ""
    word_count = len(text.split())
    token_count = len(_encoding().encode(text))
    if word_count == 0:
        tokens_per_word = 0.0
    else:
        tokens_per_word = round(token_count / word_count, 2)
    return {
        "lyrics_length_chars": len(text),
        "lyrics_length_words": word_count,
        "lyrics_length_tokens": token_count,
        "tokens_per_word": tokens_per_word,
        "lyrics_hash": hashlib.md5(text.encode("utf-8")).hexdigest(),
    }


def build_song_record(name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    """Song object in the PDF example key order."""
    return {
        "name": name,
        "lyrics_length_chars": metrics["lyrics_length_chars"],
        "lyrics_length_words": metrics["lyrics_length_words"],
        "lyrics_length_tokens": metrics["lyrics_length_tokens"],
        "tokens_per_word": metrics["tokens_per_word"],
        "lyrics_hash": metrics["lyrics_hash"],
    }


def step_metrics(tracks: list[str], lyrics: list[str]) -> list[dict[str, Any]]:
    """Step 4. Metrics for each track, in the album's original order."""
    if len(tracks) != len(lyrics):
        raise PipelineError("Lyrics count does not match the track list.")
    return [
        build_song_record(name, compute_song_metrics(text))
        for name, text in zip(tracks, lyrics)
    ]


def step_analysis(
    artist: str, album_name: str, songs: list[dict[str, Any]]
) -> dict[str, Any]:
    """Step 5. Analysis object in the required key order."""
    if not songs:
        raise PipelineError("Cannot build an analysis with no songs.")
    total = int(sum(song["lyrics_length_tokens"] for song in songs))
    average = round(total / len(songs), 2)
    return {
        "artist": artist,
        "album_name": album_name,
        "songs": [build_song_record(song["name"], song) for song in songs],
        "total_tokens_all_songs": total,
        "avg_tokens_per_song": average,
    }


def build_token_string(songs: list[dict[str, Any]]) -> str:
    """Step 6. Comma-separated token counts with no spaces."""
    return ",".join(str(song["lyrics_length_tokens"]) for song in songs)


def embed_token_string(token_string: str) -> list[float]:
    """Step 7. Encode the token string to a 768-float vector on CPU."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(1)
    model = SentenceTransformer(
        EMBED_MODEL, trust_remote_code=True, device="cpu"
    )
    model.eval()
    vector = model.encode(
        EMBED_PREFIX + token_string,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    )
    if getattr(vector, "ndim", 1) == 2:
        vector = vector[0]
    values = [float(value) for value in vector]
    if len(values) != EMBED_DIM:
        raise PipelineError(
            f"Embedding length is {len(values)}, expected {EMBED_DIM}."
        )
    return values


def format_embedding(vector: Any) -> str:
    """Format 768 floats with 10 decimal places, joined by commas and no spaces."""
    values = [float(value) for value in vector]
    if len(values) != EMBED_DIM:
        raise PipelineError(
            f"Embedding length is {len(values)}, expected {EMBED_DIM}."
        )
    return ",".join(f"{value:.10f}" for value in values)


def hash_embedding_string(formatted: str) -> str:
    """Step 8. MD5 hex digest of the standardized embedding string."""
    return hashlib.md5(formatted.encode("utf-8")).hexdigest()


def step_embedding_hash(token_string: str, config: Config) -> str:
    """Embed the step-6 string, or reuse a cached standardized vector."""
    material = json.dumps(
        {"model": EMBED_MODEL, "prefix": EMBED_PREFIX, "text": token_string},
        sort_keys=True,
    )
    cached = cache_read(config.cache_dir, "embedding", material, config.refresh_cache)
    if isinstance(cached, dict) and isinstance(cached.get("formatted"), str):
        logger.info("Using cached embedding")
        return hash_embedding_string(cached["formatted"])
    logger.info("Step 7: embedding token string")
    formatted = format_embedding(embed_token_string(token_string))
    cache_write(config.cache_dir, "embedding", material, {"formatted": formatted})
    logger.info("Step 8: hashing embedding")
    return hash_embedding_string(formatted)


def run_to_analysis(url: str, config: Config) -> dict[str, Any]:
    """Run steps 1 through 5 and return the analysis object."""
    artist = step_extract_artist(url, config)
    album = step_fetch_debut_album(artist, config)
    lyrics = step_fetch_lyrics(str(album["artist"]), list(album["tracks"]), config)
    songs = step_metrics(list(album["tracks"]), lyrics)
    return step_analysis(str(album["artist"]), str(album["album_name"]), songs)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Print step-5 JSON or the step-8 hash. Logs and errors go to stderr."""
    parser = argparse.ArgumentParser(
        description="Build debut-album lyric metrics from a YouTube song URL."
    )
    parser.add_argument("url", help="YouTube watch?v= or youtu.be URL")
    parser.add_argument("mode", choices=("json", "hash"))
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Ignore .cache and call Apify, OpenRouter, and the embedder again.",
    )
    args = parser.parse_args(argv)
    configure_logging()
    try:
        normalized = validate_youtube_url(args.url)
        config = load_config(refresh=args.refresh_cache)
        logger.info("Model: %s", config.model)
        analysis = run_to_analysis(normalized, config)
        if args.mode == "json":
            sys.stdout.write(
                json.dumps(analysis, ensure_ascii=False, indent=2) + "\n"
            )
        else:
            token_string = build_token_string(analysis["songs"])
            logger.info("Step 6: token string %s", token_string)
            digest = step_embedding_hash(token_string, config)
            sys.stdout.write(digest + "\n")
        return 0
    except PipelineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("Unexpected failure")
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
