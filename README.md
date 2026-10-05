🎀 # YouTube AI Scraping Agent 
🎀
<small>Hafize Talya Keysan · AIMultiple technical assessment</small>

CLI for the AIMultiple hiring assessment. Given a YouTube song URL, I resolve the artist, ask an LLM for that artist's debut studio album, scrape the original-edition Genius lyrics through Apify only, compute tiktoken metrics, and optionally embed the comma-separated token counts with local `nomic-embed-text-v1.5` to produce a final MD5.

---


## Setup

Python 3.10+ is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

I pinned `torch==2.2.2` with `numpy==1.26.4` because 2.2.2 is the newest PyTorch release that still ships an Intel macOS wheel, and that wheel does not support NumPy 2. `sentence-transformers==3.4.1`, `apify-client==3.2.1`, and the other packages are also pinned so installs stay reproducible. The first `hash` run downloads `nomic-ai/nomic-embed-text-v1.5` from Hugging Face into the local model cache; that is the embedding model itself, not a third-party API.

---

## Environment for your evaluation

```bash
APIFY_API_KEY=your_apify_token
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_MODEL=openai/gpt-5.2
```

During development I temporarily used `nvidia/nemotron-3-super-120b-a12b:free` (supports JSON `response_format`) to save credits. Set `REFRESH_CACHE=1` or pass `--refresh-cache` to ignore `.cache/`.

---

## Usage / output contract

Stdout is only the step-5 JSON, or only the step-8 MD5. I send progress and failures to stderr. On any failure I print a clear `Error: ...` message and exit with code 1, without partial results.

```bash
python3 Talya_Keysan_YouTube_AI.py "https://www.youtube.com/watch?v=rSaC-YbSDpo" json
python3 Talya_Keysan_YouTube_AI.py "https://www.youtube.com/watch?v=rSaC-YbSDpo" hash
python3 Talya_Keysan_YouTube_AI.py "https://youtu.be/rSaC-YbSDpo" json --refresh-cache
```

Validate JSON purity with:

```bash
python3 Talya_Keysan_YouTube_AI.py "https://www.youtube.com/watch?v=rSaC-YbSDpo" json | python3 -m json.tool
```

---

## Pipeline

1. `streamers/youtube-scraper` reads channel name and title for one video (no subtitles / AI summaries). I strip suffixes such as `VEVO`, `- Topic`, and `Official`. If the name is still ambiguous, OpenRouter returns a canonical artist string.

2. OpenRouter returns the debut studio album: original edition only, Genius titles, original release order as `{"artist", "album_name", "tracks"}`. Invalid JSON is retried up to three times. I send `temperature=0` and `seed=42` when the model accepts them.

3. `apify/google-search-scraper` searches `site:genius.com` for every track in one run. I keep the first matching lyric URL (ends with `-lyrics`, slug matches artist and track). Album / artist / annotation pages and non-studio editions are dropped. `apify/web-scraper` then opens the chosen URLs in one run. The page function reads `[data-lyrics-container="true"]`, removes `[data-exclude-from-selection="true"]`, turns `<br>` into newlines, and joins containers with a newline. I remap results by URL, never by dataset position.

4. `tiktoken` `cl100k_base` supplies character, word, and token counts, tokens per word rounded to 2 places, and an MD5 of the lyric text.

5. Analysis JSON uses the assessment example key order.

6. Token counts are joined with commas and no spaces (for example `395,703,470`).

7. Local `nomic-ai/nomic-embed-text-v1.5` encodes that string on CPU to 768 floats.

8. Each float is formatted with 10 decimal places, joined with commas, and hashed with MD5.

---

## Design decisions and revisions

**No embedding prefix.** I keep `EMBED_PREFIX = ""`. Nomic task prefixes (`search_document:`, `search_query:`) specialize vectors for retrieval. Step 6 is a raw token-count string, not a document or query, so a prefix would change the 768-vector and the final MD5. I do not truncate dimensions.

**Lyrics normalization.** I only use Genius lyric containers. Contributor counts, translations, the song “Lyrics” title line, and recommendation blocks marked `data-exclude-from-selection` are excluded. Section tags such as `[Verse 1]` stay. Carriage returns become `\n`, ends are stripped, internal blank lines stay. The assessment PDF screenshot includes some header blob text; excluding that header is intentional, so character/word counts can differ slightly from a scrape that keeps the blob.

**Determinism.** I aim for the same YouTube URL to produce the same JSON and hash on the same machine. Temperature starts at 0 and seed 42 is sent on the first OpenRouter attempt. Validated LLM and Apify responses live under `.cache/`. YouTube rows rematch by video id, search rows by query text, lyric rows by URL. Embeddings run on CPU in eval mode with fixed torch/NumPy seeds. Song order follows the album track list (original release order), not Apify’s return order.

**OpenRouter parameter fallback (temperature / seed / response_format).** I initially dropped only `seed` and `response_format` on HTTP 400. Some models may also reject `temperature`. Leaving that case unhandled would waste three identical retries and fail the pipeline. I still *prefer* `temperature=0` for determinism, but if the API error body names `temperature`, I remove only that field and retry—same pattern as seed. I do not silently omit temperature on the first request.

**Genius slug matching.** I fold accents (`Beyoncé` → `beyonce`), strip apostrophes (`Should've` → `shouldve`), and spell `&` as `and`, matching Genius slug conventions. I removed an earlier substring blacklist that wrongly rejected titles containing `live`, `mix`, or `radio` (for example Alive, Mixed Emotions, Radio Ga Ga). Extra edition tokens (remix, live, extended, …) are still rejected when they are not part of the song title itself. I also ran a live Taylor Swift URL end-to-end; tracks like `Should've Said No` and `Mary's Song (Oh My My My)` resolved to `shouldve` / `Marys` Genius slugs and scraped successfully.

**Actors and proxy.** I only use `streamers/youtube-scraper`, `apify/google-search-scraper`, and `apify/web-scraper`. I never call Genius or YouTube directly. The web scraper uses Apify residential proxy because Genius returns HTTP 403 to many datacenter IPs. Residential proxy access is required. `respectRobotsTxtFile` is off so lyric pages load; Genius otherwise blocks them via robots.txt. If a track still has no lyrics after one alternate query, I raise an error that names the track.


## Tests

```bash
python3 -m unittest discover -s tests -v
```

I cover artist cleaning, URL checks, Genius slug/apostrophe/accent matching, lyric normalization, metrics, the token string, embedding formatting on a fake 768-vector, the hash, OpenRouter field-drop retries (including temperature), and the CLI contract with mocked Apify/OpenRouter. Unit tests do not use the network.


## 🦢 Known limitations

The debut album and its order come from the LLM. A different model, or disagreement with the assessment’s Madonna sample, changes the song list, token string, and hash. I do not treat the PDF sample as an answer key.

On this machine, embedding the sample token string `395,703,470,622,561,950,712,634` with an empty prefix produced MD5 `7784deae488fb9cd76189e9b68b3a611`; the assessment sample hash is `4ae6acfbd3ccc56d4a62b3f3a4f3eb1f`. I did not force a match by adding a Nomic prefix or changing float formatting.

Genius markup can change. If `data-lyrics-container` is missing, that track fails instead of receiving empty lyrics.

Label-style channels such as `Warner Records` or `Sony Music` are treated as ambiguous so I ask the LLM instead of treating the label as the artist. Other brand channels without an `Artist - Song` title can still be hard to detect automatically.

The same token string can still produce a different 10-decimal embedding string on another CPU or PyTorch build. Cached embedding text keeps repeat runs identical on one machine.

Apify trial credits are limited. Repeated runs reuse `.cache/` unless `--refresh-cache` is set. A cold album with many tracks (for example Taylor Swift’s debut, 11 songs) can take ~10–20 minutes on the first lyrics scrape because of residential proxy concurrency; later runs are much faster from `.cache/`.

---

