"""Unit tests for pure pipeline functions and mocked network steps."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import Talya_Keysan_YouTube_AI as app  # noqa: E402

EXAMPLE_URL = "https://www.youtube.com/watch?v=rSaC-YbSDpo"
PDF_TOKEN_COUNTS = [395, 703, 470, 622, 561, 950, 712, 634]


class ArtistCleaningTests(unittest.TestCase):
    def test_strips_known_suffixes(self) -> None:
        self.assertEqual(app.clean_artist_name("MadonnaVEVO"), "Madonna")
        self.assertEqual(app.clean_artist_name("Madonna - Topic"), "Madonna")
        self.assertEqual(app.clean_artist_name("Madonna Official"), "Madonna")
        self.assertEqual(
            app.clean_artist_name("Taylor Swift - Official Artist Channel"),
            "Taylor Swift",
        )
        self.assertEqual(app.clean_artist_name("  Madonna   VEVO  "), "Madonna")
        self.assertEqual(app.clean_artist_name("MadonnaVEVO - Topic"), "Madonna")

    def test_ambiguous_names(self) -> None:
        self.assertTrue(app.artist_name_is_ambiguous("", "Holiday"))
        self.assertTrue(app.artist_name_is_ambiguous("Official Artist Channel", "Holiday"))
        self.assertTrue(app.artist_name_is_ambiguous("Topic", "Holiday"))
        self.assertTrue(
            app.artist_name_is_ambiguous("Random Channel", "Madonna - Holiday")
        )
        self.assertTrue(app.artist_name_is_ambiguous("Warner Records", "Holiday"))
        self.assertTrue(app.artist_name_is_ambiguous("Sony Music", "Holiday"))
        self.assertFalse(app.artist_name_is_ambiguous("Madonna", "Holiday"))
        self.assertFalse(
            app.artist_name_is_ambiguous("Madonna", "Madonna - Holiday")
        )


class UrlValidationTests(unittest.TestCase):
    def test_accepts_watch_and_short_links(self) -> None:
        canonical = "https://www.youtube.com/watch?v=rSaC-YbSDpo"
        self.assertEqual(app.validate_youtube_url(EXAMPLE_URL), canonical)
        self.assertEqual(
            app.validate_youtube_url("https://youtu.be/rSaC-YbSDpo"), canonical
        )
        self.assertEqual(
            app.validate_youtube_url("https://m.youtube.com/watch?v=rSaC-YbSDpo&t=3"),
            canonical,
        )
        self.assertEqual(
            app.validate_youtube_url("https://music.youtube.com/watch?v=rSaC-YbSDpo"),
            canonical,
        )

    def test_rejects_bad_urls(self) -> None:
        for value in ("", "https://example.com/watch?v=rSaC-YbSDpo", "not a url",
                      "https://www.youtube.com/watch?v=short",
                      "https://www.youtube.com/channel/UC123"):
            with self.assertRaises(app.PipelineError):
                app.validate_youtube_url(value)


class GeniusMatchTests(unittest.TestCase):
    def test_accepts_lyric_slug(self) -> None:
        self.assertTrue(
            app.genius_url_matches(
                "https://genius.com/Madonna-holiday-lyrics", "Madonna", "Holiday"
            )
        )
        self.assertTrue(
            app.genius_url_matches(
                "https://www.genius.com/Madonna-i-know-it-lyrics",
                "Madonna",
                "I Know It",
            )
        )

    def test_rejects_non_lyric_pages_and_editions(self) -> None:
        self.assertFalse(
            app.genius_url_matches(
                "https://genius.com/albums/Madonna/Madonna", "Madonna", "Holiday"
            )
        )
        self.assertFalse(
            app.genius_url_matches(
                "https://genius.com/artists/Madonna", "Madonna", "Holiday"
            )
        )
        self.assertFalse(
            app.genius_url_matches(
                "https://genius.com/Madonna-holiday-extended-version-lyrics",
                "Madonna",
                "Holiday",
            )
        )
        self.assertFalse(
            app.genius_url_matches(
                "https://example.com/Madonna-holiday-lyrics", "Madonna", "Holiday"
            )
        )
        self.assertFalse(
            app.genius_url_matches(
                "https://genius.com/annotations/Madonna-holiday", "Madonna", "Holiday"
            )
        )

    def test_fallback_canonical_url(self) -> None:
        self.assertEqual(
            app.fallback_genius_url("Madonna", "Physical Attraction"),
            "https://genius.com/Madonna-Physical-Attraction-lyrics",
        )

    def test_apostrophes_accents_and_ampersands_match_genius_slugs(self) -> None:
        cases = [
            (
                "Taylor Swift",
                "Should've Said No",
                "https://genius.com/Taylor-swift-shouldve-said-no-lyrics",
            ),
            ("Beyoncé", "Halo", "https://genius.com/Beyonce-halo-lyrics"),
            (
                "Florence & The Machine",
                "Dog Days Are Over",
                "https://genius.com/Florence-and-the-machine-dog-days-are-over-lyrics",
            ),
        ]
        for artist, track, url in cases:
            with self.subTest(artist=artist, track=track):
                self.assertTrue(app.genius_url_matches(url, artist, track))

        self.assertEqual(
            app.fallback_genius_url("Taylor Swift", "Should've Said No"),
            "https://genius.com/Taylor-Swift-Shouldve-Said-No-lyrics",
        )
        self.assertEqual(
            app.fallback_genius_url("Beyoncé", "Halo"),
            "https://genius.com/Beyonce-Halo-lyrics",
        )

    def test_title_words_are_not_rejected_as_edition_markers(self) -> None:
        cases = [
            ("Pearl Jam", "Alive", "https://genius.com/Pearl-jam-alive-lyrics"),
            (
                "The Rolling Stones",
                "Mixed Emotions",
                "https://genius.com/The-rolling-stones-mixed-emotions-lyrics",
            ),
            ("Queen", "Radio Ga Ga", "https://genius.com/Queen-radio-ga-ga-lyrics"),
        ]
        for artist, track, url in cases:
            with self.subTest(track=track):
                self.assertTrue(app.genius_url_matches(url, artist, track))

    def test_borderline_search_skips_live_remix_pages(self) -> None:
        urls = [
            "https://genius.com/Madonna-borderline-live-lyrics",
            "https://genius.com/Madonna-borderline-dub-remix-lyrics",
        ]
        self.assertIsNone(app.pick_genius_url(urls, "Madonna", "Borderline"))
        self.assertTrue(
            app.genius_url_matches(
                "https://genius.com/Madonna-borderline-lyrics", "Madonna", "Borderline"
            )
        )

    def test_picks_the_first_plausible_url(self) -> None:
        urls = [
            "https://genius.com/albums/Madonna/Madonna",
            "https://genius.com/Madonna-holiday-remix-lyrics",
            "https://genius.com/Madonna-holiday-lyrics",
            "https://genius.com/Madonna-holiday-live-lyrics",
        ]
        self.assertEqual(
            app.pick_genius_url(urls, "Madonna", "Holiday"),
            "https://genius.com/Madonna-holiday-lyrics",
        )

    def test_search_results_map_by_query_not_position(self) -> None:
        holiday = app.primary_genius_query("Madonna", "Holiday")
        burning = app.primary_genius_query("Madonna", "Burning Up")
        items = [
            {
                "searchQuery": {"term": burning},
                "organicResults": [
                    {"url": "https://genius.com/Madonna-burning-up-lyrics"}
                ],
            },
            {
                "searchQuery": {"term": holiday},
                "organicResults": [
                    {"url": "https://genius.com/Madonna-holiday-remix-lyrics"},
                    {"url": "https://genius.com/Madonna-holiday-lyrics"},
                ],
            },
        ]
        chosen = app.match_search_results(
            "Madonna",
            {"Holiday": holiday, "Burning Up": burning},
            items,
        )
        self.assertEqual(
            chosen["Holiday"], "https://genius.com/Madonna-holiday-lyrics"
        )
        self.assertEqual(
            chosen["Burning Up"], "https://genius.com/Madonna-burning-up-lyrics"
        )


class LyricsNormalizeTests(unittest.TestCase):
    def test_strips_header_and_normalizes_newlines(self) -> None:
        raw = (
            "61 Contributors\r\nTranslations\r\nHoliday Lyrics\r\n"
            "[Verse 1]\r\nHoliday\r\n"
        )
        self.assertEqual(
            app.normalize_lyrics(raw, "Holiday"),
            "[Verse 1]\nHoliday",
        )

    def test_keeps_internal_blank_lines(self) -> None:
        self.assertEqual(
            app.normalize_lyrics("[Verse 1]\n\nHello\n", "Holiday"),
            "[Verse 1]\n\nHello",
        )


class MetricsTests(unittest.TestCase):
    def test_counts_and_hash(self) -> None:
        lyrics = "Hello world"
        metrics = app.compute_song_metrics(lyrics)
        self.assertEqual(metrics["lyrics_length_chars"], 11)
        self.assertEqual(metrics["lyrics_length_words"], 2)
        self.assertEqual(
            metrics["lyrics_length_tokens"],
            len(app._encoding().encode(lyrics)),
        )
        self.assertEqual(
            metrics["tokens_per_word"],
            round(metrics["lyrics_length_tokens"] / 2, 2),
        )
        self.assertEqual(
            metrics["lyrics_hash"],
            hashlib.md5(lyrics.encode("utf-8")).hexdigest(),
        )

    def test_zero_words_do_not_divide(self) -> None:
        metrics = app.compute_song_metrics("")
        self.assertEqual(metrics["lyrics_length_words"], 0)
        self.assertEqual(metrics["tokens_per_word"], 0.0)
        self.assertEqual(
            metrics["lyrics_hash"],
            hashlib.md5(b"").hexdigest(),
        )


class AnalysisTests(unittest.TestCase):
    def test_pdf_example_arithmetic_and_key_order(self) -> None:
        songs = []
        for index, tokens in enumerate(PDF_TOKEN_COUNTS):
            songs.append(
                {
                    "name": f"Song{index}",
                    "lyrics_length_chars": 1,
                    "lyrics_length_words": 1,
                    "lyrics_length_tokens": tokens,
                    "tokens_per_word": 1.0,
                    "lyrics_hash": "abc",
                }
            )
        analysis = app.step_analysis("Madonna", "Madonna", songs)
        self.assertEqual(
            list(analysis.keys()),
            [
                "artist",
                "album_name",
                "songs",
                "total_tokens_all_songs",
                "avg_tokens_per_song",
            ],
        )
        self.assertEqual(
            list(analysis["songs"][0].keys()),
            [
                "name",
                "lyrics_length_chars",
                "lyrics_length_words",
                "lyrics_length_tokens",
                "tokens_per_word",
                "lyrics_hash",
            ],
        )
        self.assertEqual(analysis["total_tokens_all_songs"], 5047)
        self.assertEqual(analysis["avg_tokens_per_song"], 630.88)
        self.assertEqual(app.build_token_string(analysis["songs"]),
                         "395,703,470,622,561,950,712,634")
        self.assertNotIn(" ", app.build_token_string(analysis["songs"]))

    def test_schema_rejection(self) -> None:
        with self.assertRaises(app.InvalidModelOutput):
            app.validate_album_payload({"artist": "", "album_name": "X", "tracks": ["A"]})
        with self.assertRaises(app.InvalidModelOutput):
            app.validate_album_payload({"artist": "A", "album_name": "X", "tracks": []})
        with self.assertRaises(app.InvalidModelOutput):
            app.validate_artist_payload({"artist": "  "})
        valid = app.validate_album_payload(
            {"artist": "Madonna", "album_name": "Madonna", "tracks": ["Holiday"]}
        )
        self.assertEqual(valid["tracks"], ["Holiday"])


class EmbeddingFormatTests(unittest.TestCase):
    def test_fake_vector_format_and_hash(self) -> None:
        vector = [0.0] * 768
        vector[0] = 0.1234567891
        vector[1] = -0.9876
        vector[2] = 2
        formatted = app.format_embedding(vector)
        self.assertTrue(
            formatted.startswith("0.1234567891,-0.9876000000,2.0000000000,")
        )
        self.assertEqual(formatted.count(","), 767)
        self.assertNotIn(" ", formatted)
        self.assertEqual(
            app.hash_embedding_string(formatted),
            hashlib.md5(formatted.encode("utf-8")).hexdigest(),
        )

    def test_rejects_wrong_length(self) -> None:
        with self.assertRaises(app.PipelineError):
            app.format_embedding([0.1, 0.2])

    def test_embed_uses_empty_prefix_and_cpu(self) -> None:
        self.assertEqual(app.EMBED_PREFIX, "")
        fake_vector = [0.25] * 768
        with mock.patch("sentence_transformers.SentenceTransformer") as cls, mock.patch(
            "torch.manual_seed"
        ), mock.patch("torch.set_num_threads"), mock.patch("numpy.random.seed"):
            instance = cls.return_value
            instance.encode.return_value = fake_vector
            result = app.embed_token_string("395,703")
        cls.assert_called_once_with(
            app.EMBED_MODEL, trust_remote_code=True, device="cpu"
        )
        instance.eval.assert_called_once()
        encoded = instance.encode.call_args[0][0]
        self.assertEqual(encoded, "395,703")
        self.assertEqual(instance.encode.call_args.kwargs["normalize_embeddings"], False)
        self.assertEqual(result, fake_vector)


class SourceContractTests(unittest.TestCase):
    def test_allowed_actors_and_default_model(self) -> None:
        source = (ROOT / "Talya_Keysan_YouTube_AI.py").read_text(encoding="utf-8")
        self.assertIn('DEFAULT_MODEL = "openai/gpt-5.2"', source)
        self.assertIn("streamers/youtube-scraper", source)
        self.assertIn("apify/google-search-scraper", source)
        self.assertIn("apify/web-scraper", source)
        self.assertNotIn("lyricsgenius", source)
        self.assertNotIn("selenium", source)
        self.assertIn('[data-lyrics-container="true"]', app.LYRICS_PAGE_FUNCTION)
        self.assertIn(
            '[data-exclude-from-selection="true"]', app.LYRICS_PAGE_FUNCTION
        )
        self.assertIn("replaceWith('\\n')", app.LYRICS_PAGE_FUNCTION)
        self.assertIn("parts.join('\\n')", app.LYRICS_PAGE_FUNCTION)


class ClientTests(unittest.TestCase):
    def test_actor_cache_and_retry(self) -> None:
        cache_dir = Path(tempfile.mkdtemp())
        config = app.Config("apify", "openrouter", app.DEFAULT_MODEL, False, cache_dir)
        calls = {"count": 0}

        def flaky(token: str, actor: str, run_input: dict) -> list[dict]:
            calls["count"] += 1
            if calls["count"] < 3:
                raise RuntimeError("temporary")
            return [{"url": "https://www.youtube.com/watch?v=rSaC-YbSDpo"}]

        with mock.patch.object(app, "execute_actor", side_effect=flaky):
            items = app.run_actor(
                config, app.APIFY_YOUTUBE_ACTOR, {"startUrls": []}, sleeper=lambda _s: None
            )
            again = app.run_actor(
                config, app.APIFY_YOUTUBE_ACTOR, {"startUrls": []}, sleeper=lambda _s: None
            )
        self.assertEqual(items, again)
        self.assertEqual(calls["count"], 3)
        with self.assertRaises(app.PipelineError):
            app.run_actor(config, "apify/cheerio-scraper", {}, sleeper=lambda _s: None)

    def test_web_scraper_errors_are_not_cached(self) -> None:
        cache_dir = Path(tempfile.mkdtemp())
        config = app.Config("apify", "openrouter", app.DEFAULT_MODEL, False, cache_dir)
        errors = [{"#error": True, "#debug": {"url": "https://genius.com/x-lyrics"}}]

        def fail_usable(token: str, actor: str, run_input: dict) -> list[dict]:
            return errors

        with mock.patch.object(app, "execute_actor", side_effect=fail_usable):
            with self.assertRaises(app.PipelineError):
                app.run_actor(
                    config,
                    app.APIFY_WEB_ACTOR,
                    app.web_actor_input(["https://genius.com/Madonna-holiday-lyrics"]),
                    sleeper=lambda _s: None,
                )
        self.assertEqual(list(cache_dir.glob("apify/*.json")), [])

    def test_web_scraper_empty_lyrics_are_not_cached(self) -> None:
        cache_dir = Path(tempfile.mkdtemp())
        config = app.Config("apify", "openrouter", app.DEFAULT_MODEL, False, cache_dir)
        empty = [
            {
                "url": "https://genius.com/Madonna-holiday-lyrics",
                "lyrics": "",
            }
        ]

        with mock.patch.object(app, "execute_actor", return_value=empty):
            items = app.run_actor(
                config,
                app.APIFY_WEB_ACTOR,
                app.web_actor_input(["https://genius.com/Madonna-holiday-lyrics"]),
                sleeper=lambda _s: None,
            )
        self.assertEqual(items, empty)
        self.assertEqual(list(cache_dir.glob("apify/*.json")), [])

    def test_llm_json_retry_then_cache(self) -> None:
        cache_dir = Path(tempfile.mkdtemp())
        config = app.Config("apify", "openrouter", app.DEFAULT_MODEL, False, cache_dir)
        responses = iter(
            [
                "not json",
                json.dumps({"artist": "Madonna", "album_name": "Madonna", "tracks": ["Holiday"]}),
            ]
        )

        def fake_post(config: app.Config, messages: list[dict]) -> str:
            return next(responses)

        with mock.patch.object(app, "post_openrouter", side_effect=fake_post):
            first = app.request_json(
                config, [], "album-key", app.validate_album_payload
            )
            second = app.request_json(
                config, [], "album-key", app.validate_album_payload
            )
        self.assertEqual(first, second)
        self.assertEqual(first["tracks"], ["Holiday"])

    def test_seed_rejection_retries_without_seed(self) -> None:
        config = app.Config("apify", "openrouter", app.DEFAULT_MODEL, True, Path(".cache"))
        seen: list[dict] = []

        def fake_http(url: str, headers: dict, payload: dict, timeout: float) -> tuple[int, str]:
            seen.append(dict(payload))
            if "seed" in payload:
                return 400, '{"error":"seed is not supported"}'
            body = {
                "choices": [
                    {"message": {"content": '{"artist":"Madonna"}'}}
                ]
            }
            return 200, json.dumps(body)

        with mock.patch.object(app, "http_post", side_effect=fake_http):
            text = app.post_openrouter(config, [{"role": "user", "content": "hi"}])
        self.assertEqual(text, '{"artist":"Madonna"}')
        self.assertIn("seed", seen[0])
        self.assertNotIn("seed", seen[1])
        self.assertEqual(seen[1]["temperature"], 0)
        self.assertEqual(seen[1]["model"], "openai/gpt-5.2")

    def test_temperature_rejection_retries_without_temperature(self) -> None:
        config = app.Config("apify", "openrouter", app.DEFAULT_MODEL, True, Path(".cache"))
        seen: list[dict] = []

        def fake_http(url: str, headers: dict, payload: dict, timeout: float) -> tuple[int, str]:
            seen.append(dict(payload))
            if "temperature" in payload:
                return 400, '{"error":"unsupported parameter: temperature"}'
            body = {
                "choices": [
                    {"message": {"content": '{"artist":"Madonna"}'}}
                ]
            }
            return 200, json.dumps(body)

        with mock.patch.object(app, "http_post", side_effect=fake_http):
            text = app.post_openrouter(config, [{"role": "user", "content": "hi"}])
        self.assertEqual(text, '{"artist":"Madonna"}')
        self.assertIn("temperature", seen[0])
        self.assertEqual(seen[0]["temperature"], 0)
        self.assertNotIn("temperature", seen[1])
        self.assertIn("seed", seen[1])
        self.assertEqual(seen[1]["model"], "openai/gpt-5.2")


def _config(tmp: Path) -> app.Config:
    return app.Config("apify-key", "openrouter-key", app.DEFAULT_MODEL, False, tmp)


class MockedPipelineTests(unittest.TestCase):
    def test_json_mode_stdout_is_only_json(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        holiday = "61 Contributors\nHoliday Lyrics\n[Verse 1]\nHoliday celebrate"
        burning = "[Verse 1]\nBurning up"
        holiday_query = app.primary_genius_query("Madonna", "Holiday")
        burning_query = app.primary_genius_query("Madonna", "Burning Up")

        def fake_actor(token: str, actor: str, run_input: dict) -> list[dict]:
            if actor == app.APIFY_YOUTUBE_ACTOR:
                return [
                    {
                        "id": "rSaC-YbSDpo",
                        "channelName": "MadonnaVEVO",
                        "title": "Madonna - Holiday (Official Video)",
                        "url": EXAMPLE_URL,
                    }
                ]
            if actor == app.APIFY_SEARCH_ACTOR:
                return [
                    {
                        "searchQuery": {"term": burning_query},
                        "organicResults": [
                            {"url": "https://genius.com/Madonna-burning-up-lyrics"}
                        ],
                    },
                    {
                        "searchQuery": {"term": holiday_query},
                        "organicResults": [
                            {"url": "https://genius.com/Madonna-holiday-lyrics"}
                        ],
                    },
                ]
            if actor == app.APIFY_WEB_ACTOR:
                return [
                    {
                        "requestedUrl": "https://genius.com/Madonna-burning-up-lyrics",
                        "url": "https://genius.com/Madonna-burning-up-lyrics",
                        "lyrics": burning,
                    },
                    {
                        "requestedUrl": "https://genius.com/Madonna-holiday-lyrics",
                        "url": "https://genius.com/Madonna-holiday-lyrics",
                        "lyrics": holiday,
                    },
                ]
            raise AssertionError(actor)

        album_body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "artist": "Madonna",
                                    "album_name": "Madonna",
                                    "tracks": ["Holiday", "Burning Up"],
                                }
                            )
                        }
                    }
                ]
            }
        )

        def fake_http(url: str, headers: dict, payload: dict, timeout: float) -> tuple[int, str]:
            self.assertEqual(url, app.OPENROUTER_URL)
            self.assertEqual(payload["model"], "openai/gpt-5.2")
            self.assertEqual(payload["temperature"], 0)
            return 200, album_body

        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch.object(app, "execute_actor", side_effect=fake_actor), mock.patch.object(
            app, "http_post", side_effect=fake_http
        ), mock.patch.dict(
            os.environ,
            {
                "APIFY_API_KEY": "apify-key",
                "OPENROUTER_API_KEY": "openrouter-key",
                "YOUTUBE_AI_CACHE_DIR": str(tmp),
            },
            clear=True,
        ), mock.patch("dotenv.load_dotenv"), mock.patch("sys.stdout", stdout), mock.patch(
            "sys.stderr", stderr
        ):
            code = app.main([EXAMPLE_URL, "json"])
        self.assertEqual(code, 0)
        parsed = json.loads(stdout.getvalue())
        self.assertEqual([song["name"] for song in parsed["songs"]], ["Holiday", "Burning Up"])
        self.assertEqual(parsed["artist"], "Madonna")
        self.assertEqual(parsed["album_name"], "Madonna")
        self.assertTrue(stdout.getvalue().startswith("{\n"))
        self.assertNotIn("{", stderr.getvalue())
        holiday_metrics = app.compute_song_metrics(
            app.normalize_lyrics(holiday, "Holiday")
        )
        self.assertEqual(
            parsed["songs"][0]["lyrics_hash"], holiday_metrics["lyrics_hash"]
        )
        self.assertIn("[Verse 1]", app.normalize_lyrics(holiday, "Holiday"))
        self.assertNotIn("Contributors", app.normalize_lyrics(holiday, "Holiday"))

    def test_missing_lyrics_names_the_track(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        query = app.primary_genius_query("Madonna", "Holiday")
        alt = app.alternate_genius_query("Madonna", "Holiday")

        def fake_actor(token: str, actor: str, run_input: dict) -> list[dict]:
            if actor == app.APIFY_SEARCH_ACTOR:
                self.assertIn(run_input["queries"].split("\n")[0], {query, alt})
                return [{"searchQuery": {"term": run_input["queries"]}, "organicResults": []}]
            if actor == app.APIFY_WEB_ACTOR:
                return [
                    {
                        "url": "https://genius.com/Madonna-holiday-lyrics",
                        "requestedUrl": "https://genius.com/Madonna-holiday-lyrics",
                        "lyrics": "",
                    }
                ]
            raise AssertionError(actor)

        config = _config(tmp)
        with mock.patch.object(app, "execute_actor", side_effect=fake_actor):
            with self.assertRaises(app.PipelineError) as caught:
                app.step_fetch_lyrics("Madonna", ["Holiday"], config)
        self.assertIn("Holiday", str(caught.exception))

    def test_cli_failure_paths(self) -> None:
        stderr = io.StringIO()
        stdout = io.StringIO()
        with mock.patch("sys.stderr", stderr), mock.patch("sys.stdout", stdout):
            code = app.main(["https://example.com/not-youtube", "json"])
        self.assertEqual(code, 1)
        self.assertIn("Invalid YouTube URL", stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")

        stderr = io.StringIO()
        stdout = io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch(
            "dotenv.load_dotenv"
        ), mock.patch("sys.stderr", stderr), mock.patch("sys.stdout", stdout):
            code = app.main([EXAMPLE_URL, "hash"])
        self.assertEqual(code, 1)
        self.assertIn("APIFY_API_KEY is missing", stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")

    def test_hash_mode_uses_formatted_embedding(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        analysis = app.step_analysis(
            "Madonna",
            "Madonna",
            [
                {
                    "name": "Holiday",
                    "lyrics_length_chars": 1,
                    "lyrics_length_words": 1,
                    "lyrics_length_tokens": 395,
                    "tokens_per_word": 1.5,
                    "lyrics_hash": "abc",
                }
            ],
        )
        vector = [0.1] * 768
        stdout = io.StringIO()
        with mock.patch.object(app, "run_to_analysis", return_value=analysis), mock.patch.object(
            app, "embed_token_string", return_value=vector
        ) as embed, mock.patch.dict(
            os.environ,
            {
                "APIFY_API_KEY": "a",
                "OPENROUTER_API_KEY": "b",
                "YOUTUBE_AI_CACHE_DIR": str(tmp),
            },
            clear=True,
        ), mock.patch("dotenv.load_dotenv"), mock.patch("sys.stdout", stdout):
            code = app.main([EXAMPLE_URL, "hash"])
        self.assertEqual(code, 0)
        embed.assert_called_once_with("395")
        formatted = app.format_embedding(vector)
        self.assertEqual(
            stdout.getvalue().strip(),
            app.hash_embedding_string(formatted),
        )
        self.assertNotIn(" ", stdout.getvalue().strip())
        self.assertEqual(len(stdout.getvalue().strip()), 32)

    def test_default_model_constant(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"APIFY_API_KEY": "a", "OPENROUTER_API_KEY": "b"},
            clear=True,
        ), mock.patch("dotenv.load_dotenv"):
            config = app.load_config()
        self.assertEqual(config.model, "openai/gpt-5.2")


if __name__ == "__main__":
    unittest.main()
