"""JAI chat — same assistant and search behaviour, bugs fixed.

Fixes vs. the original chat.py:
  1. Importing chat.py used to LOAD THE WHOLE MODEL (and crash
     if the checkpoint or the `ddgs` package was missing). The
     model is now loaded lazily by load_model(), so `import chat`
     (which gui.py does) is safe, and a missing checkpoint gives
     a clear error only when you actually try to chat.
  2. `ddgs` was imported at the top, so chat crashed on any
     machine without it — even for questions that never search.
     Search no longer uses `ddgs` at all (its backends timed out
     on every question in testing, 2026-11-15): search_results()
     now uses plain HTTPS JSON APIs (DuckDuckGo Instant Answer,
     Wikipedia, wttr.in for weather), which need no extra package.
  3. Generation re-ran the ENTIRE prompt for every single
     token (O(n^2), no KV cache despite the model supporting
     one). It now prefills once and generates token-by-token
     with the model's KVCache. Same sampling, much faster.
  4. build_prompt() truncated with ids[-MAX_CONTEXT:], which
     could cut off the SYSTEM prompt entirely on a long chat.
     The system prompt is now always kept; oldest conversation
     turns are dropped first, and only then is the prompt
     trimmed from the left.
  5. Repetition penalty used to penalise tokens from the PROMPT
     too (so common words in your question got suppressed) and
     mutated the logits tensor in place. It now only penalises
     tokens the model itself generated, and works on a clone.
  6. The SEARCH loop used to leave the literal "SEARCH: ..."
     answer in conversation history, so the second generation
     saw it as a real assistant turn and could loop. The SEARCH
     turn is now removed before the search answer is generated,
     and the final answer replaces it. Search is capped at 2
     attempts instead of 3, and a failed search says so instead
     of looping.
  7. generate() now takes temperature / max_tokens arguments
     instead of only using globals, and temperature 0 means
     greedy (deterministic) instead of dividing by 0.01.
  8. BOS MISMATCH (current fix). Training (dataset.py
     encode_record_with_mask) starts every example with <BOS>,
     then <USER>..., but build_prompt() used to start straight
     at <USER> — a prompt shape the model never saw in
     training. build_prompt() now prepends exactly one <BOS>
     at the very start, and truncation always keeps it.
  9. SEARCH MORE, BUT NOT FOR EVERYTHING (current). _force_search()
     used to fire on only a few phrases ("who won", "who is
     the president/..."), so current-fact questions the model
     failed to flag with SEARCH: got garbled direct answers;
     yet a haiku about rain could over-trigger a weather
     search. It now covers explicit search requests, current/
     latest/today factual questions, prices/stocks/scores/
     news/elections/weather forecasts, CEOs/champions/winners,
     population and current officeholders — with hard guards
     so creative, math, timeless-definition, emotional-support
     and exact-instruction requests never force a search. A
     confidence fallback also searches when the model gives an
     empty/degenerate answer, or a very-low-confidence first
     token, to a factual wh-question. Wikipedia now returns
     up to 5 hits (was 2); sentence extraction, the DuckDuckGo
     fallback, wttr.in weather, and no-links-printed are kept.
     Run `python chat.py --self-test-search` for trigger cases.
"""
import argparse
import os
import re
import torch
import torch.nn.functional as F

from model import Transformer, KVCache
from tokenizer import Tokenizer
from config import *  # noqa: F401,F403

# SYSTEM_PROMPT is intentionally empty.
#
# WHY: this model was trained on data where almost every example
# has NO system message at all (and the few that do have only the
# short sentence "You are JAI, a helpful, honest, concise AI
# assistant."). The long system prompt that used to live here was
# never seen in training, and it broke generation completely:
# with it, the model's top prediction after "<ASSISTANT>" was
# <EOS> (empty answer) for most questions. With no system prompt,
# the prompt matches the training distribution and the model
# answers. The SEARCH behaviour does not need a system prompt:
# it was taught by the SEARCH examples in the training data.
# If you retrain with a system message on every example, you can
# put a prompt back here — but it must match what training used.
SYSTEM_PROMPT = ""

conversation = []
# Every user question, in order, capped at 10 — used ONLY for the
# recap, never fed to the model. The model only keeps the last 2
# turns, so a recap built from `conversation` could only ever list
# 2 questions, and the user called that lame ("really we are
# talking about '... and Make me a python Program!' thats lame!" —
# 2026-11-19). The log remembers the whole conversation's topics.
question_log = []
# Working memory is deliberately the last 2 turns. Tested 2026-11-15:
# this 13.8M model answers cleanly with 0-2 history turns, but with
# 3+ mixed-topic turns its attention dilutes and answers start
# blending history together ("The capital of Germany is Boston").
# Two turns still cover follow-ups ("And what about Germany?") and
# recaps ("what are you talking about?"), and it keeps every answer
# correct instead of letting a long chat go off the rails.
MAX_HISTORY_TURNS = 2

# Lazy singletons — nothing is loaded at import time (fix 1).
_device = None
_tokenizer = None
_model = None


def get_device():
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = Tokenizer(VOCAB_FILE)
        if not _tokenizer.word_to_id:
            raise FileNotFoundError(
                f"Tokenizer vocabulary not found: {VOCAB_FILE}. "
                "Build it first (see README) or run train.py."
            )
    return _tokenizer


def load_model(model_path=SAVE_MODEL):
    """Load (once) and return (model, tokenizer, device)."""
    global _model
    tokenizer = get_tokenizer()
    device = get_device()
    if _model is not None:
        return _model, tokenizer, device

    vocab_size = tokenizer.vocab_size()
    model = Transformer(
        vocab_size=vocab_size, dim=MODEL_DIM, num_layers=LAYERS,
        num_heads=HEADS, num_kv_heads=KV_HEADS,
        max_position_embeddings=MAX_CONTEXT, hidden_dim=FFN_DIM,
        tie_weights=TIE_WEIGHTS,
    ).to(device)

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}. Train the model first."
        )
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        if checkpoint.get("vocab_size") not in (None, vocab_size):
            raise ValueError(
                f"Checkpoint vocab_size={checkpoint.get('vocab_size')} does not "
                f"match tokenizer vocab_size={vocab_size}. Rebuild the "
                "vocabulary or retrain."
            )
        model.load_state_dict(checkpoint["model"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    _model = model
    print("Device:", device)
    return model, tokenizer, device


# --------------------------------------------------
# Internet search (lazy import — fix 2)
# earlier: search READS the pages and answers in its own words.
# The user asked for no links: the chat loop never prints a
# Title or URL any more. What is shown is either the model's
# own answer written from the page text, or (if the model
# gives nothing) sentences taken from the page itself.
# --------------------------------------------------

def _http_json(url, timeout=12):
    """GET a URL and parse the JSON body. Returns None on any failure.

    One retry: a piped test doing 8 searches in a row hit a
    transient failure on the 2nd fetch (France) and fell back to
    the 1500-char body, which cut off the Macron sentence
    (2026-11-15). A single retry after 1s fixes that class of
    failure without hammering the API.
    """
    import json as _json
    import time as _time
    import urllib.error
    import urllib.request
    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (JAI assistant)"})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return _json.loads(response.read(200_000).decode("utf-8", "replace"))
        except Exception as exc:
            if attempt == 0:
                # HTTP 429 (Too Many Requests) is a rate limit, not a
                # dead link: Wikipedia sent it after several searches
                # in a row on the user's PC (2026-11-19). Wait 5s
                # instead of 1s before the one retry.
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                    _time.sleep(5)
                else:
                    _time.sleep(1)
            else:
                print("Search request error:", exc)
    return None


def _is_weather_question(query):
    # Whole words only: a plain substring check matched "rain" inside
    # "train", so a train question got a weather report (2026-11-15).
    return re.search(r"\b(weather|rain|raining|temperature|forecast|"
                     r"snow|snowing|sunny|cloudy|windy|storm)\b",
                     query.lower()) is not None


def _extract_place(query):
    """Rough place extraction for weather questions: strip question words.

    "What is the weather tomorrow in Toledo, Ohio?" -> "Toledo, Ohio".
    Returns "" when no place is left.
    """
    q = query.strip()
    # "ok"/"okay" at the start ("ok what is the weather...") is not
    # part of the place — it leaked into "In ok Toledo Ohio"
    # (2026-11-15).
    q = re.sub(r"(?i)^(ok|okay)\s+", " ", q)
    # Explicit search commands are not part of the place either:
    # "search for the weather in Toledo" must not look up the
    # weather in "search Toledo" (current explicit-search trigger).
    q = re.sub(r"(?i)^\s*(please\s+)?(search|look up|google)"
               r"(\s+for|\s+up)?\s+", " ", q)
    q = re.sub(r"(?i)\b(what|is|the|will|would|be|like|in|at|on|for|to|"
               r"tomorrow|today|tonight|this|weekend|next|week|going|do|"
               r"does|it|rain|raining|snow|snowing|sunny|cloudy|windy|"
               r"cold|hot|temperature|forecast|weather|please|tell|me|"
               r"how|about|of|a|an)\b", " ", q)
    q = re.sub(r"\s+", " ", q).strip(" ?,.")
    return q


def _weather_result(query):
    """Weather from wttr.in (free, no key): current + tomorrow.

    Returns a {title, href, body} dict, or None.
    """
    place = _extract_place(query)
    if not place:
        return None
    import urllib.parse
    data = _http_json("https://wttr.in/" + urllib.parse.quote(place)
                      + "?format=j1")
    if not data:
        return None
    try:
        area = data["nearest_area"][0]["areaName"][0]["value"]
        cur = data["current_condition"][0]
        tomorrow = data["weather"][1]
        # .strip(): wttr.in once returned "Overcast " with a
        # trailing space, which printed as "Overcast ."
        # (2026-11-15).
        desc = cur["weatherDesc"][0]["value"].strip()
        # Say the place the user asked about, not wttr.in's nearest
        # area name (for "Toledo, Ohio" it answers "Point Place").
        body = (f"In {place}, it is currently {cur['temp_C']} degrees C "
                f"and {desc}. Tomorrow ({tomorrow['date']}): high "
                f"{tomorrow['maxtempC']} degrees C, low "
                f"{tomorrow['mintempC']} degrees C.")
        return {"title": f"Weather in {area}", "href": "", "body": body}
    except (KeyError, IndexError, TypeError):
        return None


def _clean_search_query(query):
    """Strip filler words before searching.

    "Who is the president of France right now?" must search as
    "president of France": the word "right" in "right now" made
    Wikipedia rank "Far-right politics in France" above
    "President of France". Returns the original query if cleaning
    leaves nothing.
    """
    q = query.lower()
    # Explicit search commands ("search for X", "look up X",
    # "google X") are instructions to us, not part of the topic:
    # searching Wikipedia for the literal words "search for"
    # only adds noise. Strip a leading command (and a trailing
    # "online" / "on the internet") before anything else.
    q = re.sub(r"^\s*(please\s+)?(can you\s+|could you\s+|would you\s+)?"
               r"(search|look up|google)(\s+for|\s+up)?\s+", " ", q)
    q = re.sub(r"\b(search|look up)\s+(the\s+)?(web|internet|online)\b"
               r"(\s+for)?", " ", q)
    q = re.sub(r"\s+(online|on the internet|on the web)\s*\??\s*$", " ", q)
    # Common misspelling the user typed ("governer", 2026-11-19):
    # Wikipedia only knows "governor", so the search and the
    # sentence boosts never matched. Fix it before searching.
    q = q.replace("governer", "governor")
    for phrase in ("who is the", "who are the", "who won the",
                   "who won", "what is the", "what are the",
                   "what is", "what are", "right now", "currently",
                   "at the moment", "latest", "last",
                   "today", "yesterday", "this year", "this week",
                   "this month", "tomorrow", "right", "now",
                   "please", "tell me", "can you", "could you",
                   "do you know", "and what about", "what about"):
        q = q.replace(phrase, " ")
    # NOTE: "won" was already stripped from q by the loop above
    # ("who won the"), so test the ORIGINAL query here — checking
    # q for "won" never fired (2026-11-15).
    if "won" in query.lower():
        # A winner question: the category words drag the search to
        # the award articles ("Academy Award for Best Picture"),
        # whose intros never name the latest winner. Drop them so
        # the search finds the ceremony article instead
        # ("98th Academy Awards"). Tested 2026-11-15: "oscars for
        # best film" ranked the category articles; "oscars" ranks
        # the ceremony.
        for phrase in ("for best film", "for best picture",
                       "best film", "best picture"):
            q = q.replace(phrase, " ")
    q = re.sub(r"\s+", " ", q).strip(" ?,.")
    return q or query


def _expand_followup_query(query, conversation):
    """Expand "And what about X?" using the previous question.

    Returns the expanded query ("president of Germany") or None.
    The previous user question is conversation[-2][0]: the current
    turn is conversation[-1] (generate() already appended it).
    The regex also accepts the user's typo "abotu".
    """
    m = re.match(r"(?i)^\s*(?:and\s+)?what\s+(?:about|abotu)\s+(.+?)\??\s*$",
                 query.strip())
    if not m or len(conversation) < 2:
        return None
    place = m.group(1).strip()
    if not place:
        return None
    prev = conversation[-2][0].lower()
    for kind in ("president of", "capital of"):
        if kind in prev:
            return f"{kind} {place}"
    return place


def search_results(query, max_results=5):
    """Return a list of {title, href, body} dicts, or a string error.

    No search library is used: the old `ddgs` package stopped
    working in testing (its backends time out, on this machine and
    on the user's PC — "No results found" for every question).
    Instead this uses plain HTTPS JSON APIs, which do work:
      * weather questions -> wttr.in (current + tomorrow),
      * anything else -> the Wikipedia search API (intro text
        from up to 5 top articles), falling back to the
        DuckDuckGo Instant Answer API (a short abstract).
    The main loop then either fetches the result page for more
    text or answers straight from the body — still with no links
    ever printed.
    """
    import urllib.parse
    if _is_weather_question(query):
        result = _weather_result(query)
        if result:
            return [result]
    sq = _clean_search_query(query)
    # Wikipedia first: its top article's intro usually names the
    # answer directly ("Emmanuel Macron is the president..."). The
    # DuckDuckGo abstract is looser — for "president of France" it
    # returned an abstract about the far right, which cannot answer
    # the question. DDG is the fallback for topics Wikipedia misses.
    # Up to 5 hits (current; was 2). Two was enough for the classic
    # cases — for "who won the last Super Bowl?" the general
    # article's intro never names the winner, but the second hit
    # ("List of Super Bowl champions" / "98th Academy Awards")
    # names it in its first lines (2026-11-15). With the broader
    # search triggers (CEOs, prices, elections, population) the
    # answer sentence is more often in hit 3-5 (a list article,
    # a company article, a specific election article), so fetch
    # intros for up to 5 and let sentences_from_page() pick
    # across all of them. Each hit is one extra HTTPS request;
    # 5 is the cap so a search stays a few seconds, and
    # max_results can still ask for fewer.
    n_hits = max(1, min(int(max_results or 5), 5))
    data = _http_json("https://en.wikipedia.org/w/api.php?action=query"
                      "&list=search&srlimit=5&srsearch="
                      + urllib.parse.quote(sq) + "&format=json")
    hits = (data or {}).get("query", {}).get("search", [])
    results = []
    for hit in hits[:n_hits]:
        title = hit["title"]
        page = _http_json("https://en.wikipedia.org/w/api.php?action=query"
                          "&prop=extracts&exintro&explaintext&titles="
                          + urllib.parse.quote(title) + "&format=json")
        pages = (page or {}).get("query", {}).get("pages", {})
        for entry in pages.values():
            extract = entry.get("extract", "")
            if extract:
                href = ("https://en.wikipedia.org/wiki/"
                        + urllib.parse.quote(title.replace(" ", "_")))
                # 6000 chars: the key sentence sits far into the
                # intro for some articles — the German president's
                # name ("The current officeholder is Frank-Walter
                # Steinmeier...") is past 3000 chars (2026-11-15).
                # Cut at a sentence boundary so the body never ends
                # mid-sentence: a mid-sentence cut once fused with
                # the fetched text and the mangled sentence scored
                # top ("winning its The 2026 FIFA World Cup...").
                body = extract[:6000]
                cut = body.rfind(". ", 0, 6000)
                if cut > 1000:
                    body = body[:cut + 2]
                results.append({"title": title, "href": href,
                                "body": body})
                break
    if results:
        return results
    # DuckDuckGo Instant Answer API: a short abstract, no scraping.
    data = _http_json("https://api.duckduckgo.com/?q="
                      + urllib.parse.quote(sq)
                      + "&format=json&no_html=1&skip_disambig=1")
    if data and data.get("AbstractText"):
        return [{"title": data.get("Heading", ""),
                 "href": data.get("AbstractURL", ""),
                 "body": data["AbstractText"]}]
    return "No search results found."


def internet_search(query, max_results=5):
    """Backwards-compatible text version (used by tests)."""
    results = search_results(query, max_results=max_results)
    if isinstance(results, str):
        return results
    return "\n\n".join(
        f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}"
        for r in results
    )


def fetch_page_text(url, max_chars=1500, timeout=12):
    """Fetch a page and return its readable text (no HTML, no links).

    Returns "" on any failure (blocked, timeout, too short).
    Only http/https URLs are fetched.
    """
    if not url or not url.lower().startswith(("http://", "https://")):
        return ""
    # Wikipedia: use the extracts API instead of scraping the page.
    # Scraping an article's HTML returns ~1500 chars of navigation
    # boilerplate first ("Jump to content Main menu..."), which has
    # no usable sentences — that blanked a World Cup answer
    # (2026-11-15). The API returns clean article text.
    if "wikipedia.org/wiki/" in url:
        import urllib.parse
        title = url.split("/wiki/")[-1].split("#")[0].split("?")[0]
        data = _http_json("https://en.wikipedia.org/w/api.php?action=query"
                          "&prop=extracts&explaintext&titles="
                          + urllib.parse.quote(title) + "&format=json",
                          timeout=timeout)
        pages = (data or {}).get("query", {}).get("pages", {})
        for entry in pages.values():
            extract = entry.get("extract", "")
            if extract:
                # 6000 chars, not 3000: the latest winner / current
                # president is often past the intro's first half
                # (2026-11-15: the Oscars winner and the US
                # president were both beyond 3000 chars).
                return extract[:6000]
        return ""
    try:
        import html as _html
        import urllib.request
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (JAI assistant; +https://example.com)"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(200_000)
        text = raw.decode("utf-8", errors="ignore")
        # Drop scripts and styles, then all tags.
        text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", text)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        text = _html.unescape(text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 200:
            return ""
        return text[:max_chars]
    except Exception as exc:
        print("Page fetch error:", exc)
        return ""


def answer_from_context(user_text, page_text, max_tokens=120):
    """Answer a question from page text, in the model's own words.

    The model was trained on reading-comprehension examples in
    exactly this format (Context + Question), so it can do this.
    Returns "" if the model gives nothing — the caller then falls
    back to sentences taken straight from the page.
    """
    prompt = (
        f"Context: {page_text}\n"
        f"Question: {user_text}\n"
        "Answer in one or two short sentences using only the context."
    )
    # Run with a CLEAR history: build_prompt() includes the
    # conversation, and a garbled earlier turn in history made the
    # model answer from the history instead of the context
    # (tested 2026-11-15: a weather question answered with
    # "You're welcome!" from the previous turn). Reading
    # comprehension needs the context alone.
    global conversation
    saved = list(conversation)
    conversation.clear()
    try:
        answer = generate(prompt, max_tokens=max_tokens, remember=False)
    finally:
        conversation[:] = saved
    return answer.strip()


# Words that answer a question type, boosted when the question
# asks that type. "Who won..." needs "won"/"winning"/"champion"
# sentences — plain word overlap missed them because the winner
# sentence shares no words with the question except "the"
# (tested 2026-11-15: the intro sentence won on "world"/"cup"
# while "Spain won the final..." scored 0).
_BOOSTS = (
    # "defeat" (not "defeated") so it also matches "defeating".
    # "reigning" / "most recent" (+3, not +6): the current
    # champion's sentence says "reigning champions". A +6 recency
    # boost was tried and dropped — it fired on a group-stage
    # result ("Their most recent match... Morocco won 2–1") and
    # beat the final. At +3 the final still wins (2026-11-15).
    # "best picture": for "who won the Oscars?" the answer is the
    # Best Picture winner, and without it the One Battle sentence
    # tied with a 1929 sentence ("Jannings received the award...")
    # and lost on encounter order (2026-11-15).
    ("won", ("won", "winning", "champion", "championship", "defeat",
             "victory", "beat", "title", "reigning", "most recent",
             "best picture")),
    # "head of state" was here and backfired: it made the generic
    # intro sentence ("the president is the head of state...")
    # outscore "The current president is Donald Trump..."
    # (2026-11-15). "current president" picks the right one.
    # "current officeholder" / "officeholder": Wikipedia names
    # the German president that way ("The current officeholder is
    # Frank-Walter Steinmeier..."), and the sentence contains no
    # word "president" at all (2026-11-15).
    # "leader" was here and backfired: it let generic sentences
    # ("the president is one of the world's most powerful
    # political figures and the leader of a superpower") tie with
    # "The incumbent president is Donald Trump..." (2026-11-15).
    ("president", ("president", "current president",
                   "current officeholder", "officeholder",
                   "incumbent")),
    # "governor": "who is the new governer of ohio?" (user's typo
    # "governer", 2026-11-19) picked an "Indians in the Ohio
    # Valley" sentence over the election sentence — the typo never
    # matched "governor", so the officeholder boost below never
    # fired. Same shape as president.
    ("governor", ("governor", "current governor",
                  "current officeholder", "officeholder",
                  "incumbent", "elected")),
    ("population", ("population", "residents", "inhabitants")),
    ("capital", ("capital",)),
    ("tallest", ("tallest", "highest", "metres", "meters", "feet")),
    ("oldest", ("oldest", "founded")),
    ("born", ("born", "birth")),
)


def sentences_from_page(user_text, contexts, max_sentences=2):
    """The page sentences most relevant to the question.

    This is the PRIMARY way search answers are built: the small
    model cannot do reading comprehension on long Wikipedia text
    (it returns "" or garbage — tested 2026-11-15 on ft6 and ft7),
    so the answer comes from the page's own words, picked by
    overlap with the question plus the boosts above. No links,
    no titles — just the sentences that answer the question.

    `contexts` is a list of page texts (both search results'
    bodies and fetched articles). A per-article bonus for the
    2nd result was tried and dropped: it inflated EVERY sentence
    of the list article, including its history sentences, above
    the answer in the 1st article (2026-11-15: the List of
    presidents' "The Basic Law... created the office..." beat
    "The current officeholder is Frank-Walter Steinmeier...").
    The boosts above do the real work instead. Two more signals,
    both tested 2026-11-15: for a "won" question a sentence with
    a score ("29–13") is the result sentence, while generic
    sentences ("Winning teams are awarded the Vince Lombardi
    Trophy...") only share words with the question. The score
    signal (+6) is gated on the sentence also saying
    "final"/"champion"/"title": an ungated score boost let a
    group-stage result ("Morocco won 2–1") beat the final. A
    recency boost ("most recent", "reigning") was tried and
    dropped for the same reason — it fired on that same
    group-stage sentence.
    """
    q = user_text.lower()
    boosts = set()
    for trigger, words in _BOOSTS:
        if trigger in q:
            boosts.update(words)
    is_won = "won" in q
    # Stopwords are NOT overlap words: "who"/"the"/"last"/"for"
    # match junk sentences ("people who died in office", "for Film
    # Editing") and once let a section header beat the answer
    # (2026-11-15). Only content words count.
    _STOP = {"who", "the", "what", "why", "how", "when", "where",
             "which", "with", "from", "that", "this", "and", "are",
             "was", "were", "has", "have", "for", "last", "did",
             "does", "can", "could", "would", "there", "here"}
    words = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", q)} - _STOP
    scored = []
    seen = set()
    for page_text in contexts:
        sentences = re.split(r"(?<=[.!?])\s+", page_text)
        for sentence in sentences:
            sentence = sentence.strip()
            # Must end with sentence punctuation: the search body is
            # capped at 1500 chars and can end mid-sentence
            # ("winning its "), and that fragment once got picked
            # as an answer.
            # "==" is a Wikipedia section header ("== Weimar
            # Republic ==") merged with the next line — it once got
            # picked as an answer (2026-11-15).
            if (len(sentence) < 30 or len(sentence) > 300
                    or sentence in seen
                    or "==" in sentence
                    or sentence[-1] not in ".!?"):
                continue
            seen.add(sentence)
            lower = sentence.lower()
            overlap = len(words & {w.lower()
                                   for w in re.findall(r"[A-Za-z]{3,}",
                                                       sentence)})
            boost = sum(3 for b in boosts if b in lower)
            if (is_won and re.search(r"\d+\s*[–-]\s*\d+", sentence)
                    and any(w in lower
                            for w in ("final", "champion", "title"))):
                boost += 6
            scored.append((overlap + boost, sentence))
    # Stable sort: ties keep the earlier (usually most relevant)
    # sentence first.
    scored.sort(key=lambda item: -item[0])
    picked = [s for score, s in scored[:max_sentences] if score > 0]
    if not picked:
        picked = [s for _, s in scored[:1]]
    if not picked:
        # Never return "" for non-empty text: navigation boilerplate
        # has no sentences, and a blank fallback once left JAI
        # saying nothing at all. Return the start of the text.
        for page_text in contexts:
            if page_text.strip():
                picked = [page_text.strip()[:300]]
                break
    return " ".join(picked)


# --------------------------------------------------
# Sampling
# --------------------------------------------------

def repetition_penalty(logits, generated_tokens, penalty=REPETITION_PENALTY):
    """Penalise only tokens the model generated (fix 5).

    The original penalised prompt tokens too. `logits` is cloned
    here so the caller's tensor is never mutated in place.
    """
    if penalty <= 0 or not generated_tokens:
        return logits
    logits = logits.clone()
    tokenizer = get_tokenizer()
    skip = {
        tokenizer.word_to_id.get("<PAD>", -1),
        tokenizer.word_to_id.get("<BOS>", -1),
        tokenizer.word_to_id.get("<EOS>", -1),
    }
    for token_id in set(generated_tokens[-50:]):
        if token_id in skip:
            continue
        if 0 <= token_id < logits.size(-1):
            if logits[token_id] < 0:
                logits[token_id] *= penalty
            else:
                logits[token_id] /= penalty
    return logits


def top_k_top_p(logits, top_k=TOP_K, top_p=TOP_P):
    logits = logits.clone()
    if 0 < top_k < logits.numel():
        threshold = torch.topk(logits, top_k).values[-1]
        logits[logits < threshold] = float("-inf")
    if 0 < top_p < 1:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove = cumulative > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        logits[sorted_indices[remove]] = float("-inf")
    return logits


def sample(logits, temperature=TEMPERATURE):
    if temperature is None or temperature <= 0:
        return torch.argmax(logits).item()
    logits = logits / max(temperature, 0.01)
    logits = top_k_top_p(logits)
    probs = F.softmax(logits, dim=-1)
    if not torch.isfinite(probs).all() or probs.sum().item() <= 0:
        return torch.argmax(logits).item()
    return torch.multinomial(probs, num_samples=1).item()


# --------------------------------------------------
# Prompt construction (fix 4: system prompt is never cut;
# fix 8: exactly one leading <BOS>, matching training)
# --------------------------------------------------

def build_prompt(user_text):
    tokenizer = get_tokenizer()
    # Training examples all start [BOS, <USER>, ...] (dataset.py
    # encode_record_with_mask), so the chat prompt must too —
    # otherwise position 0 / the first-token distribution at
    # inference is one the model never trained on. This BOS is
    # added exactly once, here, at the very start; history turns
    # and the current turn never add another one.
    bos_id = tokenizer.word_to_id["<BOS>"]
    # No system prompt by default (see SYSTEM_PROMPT above).
    # An empty prompt must not leave a stray <SYSTEM> token in,
    # or the prompt no longer matches the training data.
    if SYSTEM_PROMPT.strip():
        system_ids = tokenizer.encode("<SYSTEM>\n" + SYSTEM_PROMPT + "\n")
    else:
        system_ids = []

    def _turn_ids(user_message, assistant_message):
        ids = []
        ids.extend(tokenizer.encode("<USER>\n"))
        ids.extend(tokenizer.encode(user_message))
        ids.extend(tokenizer.encode("\n<ASSISTANT>\n"))
        ids.extend(tokenizer.encode(assistant_message))
        ids.extend(tokenizer.encode("\n"))
        return ids

    current_ids = []
    current_ids.extend(tokenizer.encode("<USER>\n"))
    current_ids.extend(tokenizer.encode(user_text))
    current_ids.extend(tokenizer.encode("\n<ASSISTANT>\n"))

    # Drop oldest turns first until everything fits. The +1 is
    # the leading <BOS>: it counts against MAX_CONTEXT like any
    # other token, so the prompt can never exceed the window.
    turns = list(conversation)
    while turns:
        history_ids = []
        for u, a in turns:
            history_ids.extend(_turn_ids(u, a))
        if 1 + len(system_ids) + len(history_ids) + len(current_ids) <= MAX_CONTEXT:
            return [bos_id] + system_ids + history_ids + current_ids
        turns.pop(0)

    # No history fits: keep <BOS>, the system prompt, and the
    # tail of the current prompt (the user's latest words +
    # marker). room reserves 1 token for <BOS> on top of the
    # system prompt, so truncation can never cut the BOS off.
    room = MAX_CONTEXT - len(system_ids) - 1
    if room <= 0:
        # Degenerate case (system prompt alone fills the whole
        # window; SYSTEM_PROMPT is empty by default, so this is
        # only a guard): keep <BOS> + as much system prompt as
        # fits. Never do current_ids[-0:] — that is the WHOLE
        # list, not an empty tail.
        return ([bos_id] + system_ids)[:MAX_CONTEXT]
    return [bos_id] + system_ids + current_ids[-room:]


# --------------------------------------------------
# Calculator tool (not the model)
# --------------------------------------------------
# Honest note: a 4.5M-parameter model trained for a few thousand
# steps cannot reliably do arithmetic on numbers it has never
# seen — testing showed 23 x 4 = 86, 87 + 15 = 93, 7 + 5 = 63.
# Digit-by-digit tokenization helped, but not enough. So direct
# arithmetic questions are answered by exact calculation here,
# in the same wording the model was trained on. This is a tool,
# like the internet SEARCH tool below — it does not pretend the
# model did the sum, and evaluate.py tests the MODEL alone
# (it calls generate() directly, bypassing this), so the test
# scores are not inflated by it. Word problems and everything
# else still go to the model.
import re as _re_calc


def _parse_linear_side(expr):
    """Parse 'a*x + b' (a or b may be missing) -> (a, b) or None.

    Handles '3', '.5x', '2x', '-x', 'x', '3 + .5x', '10 - 2x'.
    """
    expr = expr.strip()
    if not expr:
        return None
    expr = expr.replace("−", "-").replace("–", "-")
    # Turn every minus into "+-", then split on "+" so each
    # term keeps its sign ("10 - 2x" -> "10", "-2x").
    expr = expr.replace("-", "+-")
    coef, const = 0.0, 0.0
    for term in expr.split("+"):
        term = term.replace(" ", "")
        if not term:
            continue
        if "x" in term:
            num = term.replace("x", "")
            if num in ("", "+"):
                c = 1.0
            elif num == "-":
                c = -1.0
            else:
                try:
                    c = float(num)
                except ValueError:
                    return None
            coef += c
        else:
            try:
                const += float(term)
            except ValueError:
                return None
    return coef, const


def _fmt_num(value):
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:g}"


def solve_linear(user_text):
    """Solve a one-variable linear equation, or return None.

    e.g. "solve for x, 3 + .5x = 9" -> "x = 12."
    Handles x on either side; decimals; + - * forms like
    "2x + 5 = 13", "5x = 20", "x + 7 = 15", "10 - 2x = 4".
    Returns None for non-equations, no x, or x squared etc.
    """
    text = user_text.strip().lower()
    # "If 3x-8x+11=9 what does x equal?" — the user asks equations
    # as a sentence (2026-11-19): a leading "if" and a trailing
    # "what does x equal?" / "what is x?" must be stripped before
    # the equation can be parsed, or the solver returns None and
    # the model searches Wikipedia and answers with the remainder
    # theorem instead of solving it.
    text = re.sub(r"^if\s+", "", text)
    text = re.sub(r"\s*(what does x equal|what is x|find x|solve for x)\??\s*$", "", text)
    text = re.sub(r"^(solve|find|work out|what is)\s+(for\s+)?x[,:\s]*", "", text)
    text = re.sub(r"^(solve|find|work out)\s+", "", text)
    text = text.rstrip("?").strip()
    if "x" not in text or "=" not in text or "x^" in text or "x²" in text:
        return None
    left, _, right = text.partition("=")
    parsed_left = _parse_linear_side(left)
    parsed_right = _parse_linear_side(right)
    if parsed_left is None or parsed_right is None:
        return None
    a_left, b_left = parsed_left
    a_right, b_right = parsed_right
    a = a_left - a_right          # move all x terms to the left
    b = b_left - b_right          # move all constants to the left: a*x + b = 0
    if a == 0:
        return "Any value of x works." if b == 0 else "There is no solution for x."
    x = -b / a
    return f"x = {_fmt_num(x)}."


def solve_meeting_time(user_text):
    """Two trains heading towards each other: when do they meet?

    The model keeps getting the numbers wrong while generating
    (60+40 became 80 mph, 300/100 became 5 hours — tested
    2026-11-15 across three fine-tune rounds). Compute it exactly:
    they close the gap at v1+v2 mph, so the meeting time is
    d/(v1+v2) hours. Returns None unless both speeds and a distance
    are present and the time is a clean number.
    """
    text = user_text.strip().lower()
    if "meet" not in text or ("train" not in text and "car" not in text):
        return None
    speeds = re.findall(r"(\d+)\s*mph", text)
    dist = re.search(r"(\d+)\s*miles", text)
    if len(speeds) < 2 or not dist:
        return None
    v1, v2 = int(speeds[0]), int(speeds[1])
    d = int(dist.group(1))
    t = d / (v1 + v2)
    if abs(t * 2 - round(t * 2)) > 1e-9:
        return None
    t_str = _fmt_num(t)
    return (f"They close the gap at {v1 + v2} mph, so {d} miles takes "
            f"{t_str} hours. They meet after {t_str} hours.")


def solve_draw_probability(user_text):
    """Two balls drawn from a box: what is the chance both are red?

    Same reason as the meeting-time solver: the model answers this
    right on its own but garbles it in a conversation (it once
    searched the question and got a politician called Balls).
    Exact combinatorics: C(R,2)/C(T,2).
    """
    from fractions import Fraction
    text = user_text.strip().lower()
    if "box" not in text or "red" not in text:
        return None
    if ("take 2" not in text and "draw 2" not in text
            and "pick 2" not in text):
        return None
    m = re.search(r"box has (\d+) red balls(?: and (\d+) \w+ balls)?", text)
    if not m:
        return None
    red = int(m.group(1))
    other = int(m.group(2)) if m.group(2) else 0
    total = red + other
    if total < 2 or red < 2:
        return None
    if other == 0:
        return "It is certain — every ball in the box is red."
    p = Fraction(red * (red - 1), total * (total - 1))
    p_str = (str(p.numerator) if p.denominator == 1
             else f"{p.numerator}/{p.denominator}")
    return (f"The chance both are red is {p_str}. There are {total} balls "
            f"and {red} of them are red.")


def solve_word_problem(user_text):
    """Simple "have N, give/eat/lose M, how many left?" word problems.

    The model garbles these even fresh — "If i have 2 apples and
    give 1 away how many apples do i have?" came back as "In short,
    I don't have a favorite book..." and "if bob has 3 pickles and
    he eats 2..." as "According has 28 days. There are 29 letters
    in a leap year." (2026-11-19) — a favourites bleed and a
    February-days bleed. The dataset has word problems, but not in
    this phrasing, so compute it exactly: the first number is what
    they start with, the number after give/eat/lose is what goes
    away, and "how many ... left" / "how many ... do i have" asks
    for the difference. Only fires when there are exactly two
    numbers and a give/eat/lose verb, so real sums are untouched.
    """
    text = user_text.strip().lower()
    if "how many" not in text:
        return None
    if not re.search(r"\b(give|gives|gave|eat|eats|ate|lose|loses|lost|spend|spends|spent)\b", text):
        return None
    numbers = re.findall(r"\d+", text)
    if len(numbers) != 2:
        return None
    start = re.search(r"(?:have|has)\s+(\d+)\s+([a-z]+)", text)
    if not start:
        return None
    n1, noun = int(start.group(1)), start.group(2)
    taken = re.search(
        r"(?:give|gives|gave|eat|eats|ate|lose|loses|lost|spend|spends|spent)\D*?(\d+)",
        text)
    if not taken:
        return None
    n2 = int(taken.group(1))
    left = n1 - n2
    if left < 0:
        return None
    noun = noun[:-1] if left == 1 and noun.endswith("s") else noun
    who = re.search(r"^if\s+(\w+)\s+has", text)
    if who and who.group(1) not in ("i", "we"):
        name = who.group(1).capitalize()
        return f"{name} has {left} {noun} left."
    if "do i have" in text or " do i " in text or text.startswith("if i "):
        return f"You have {left} {noun} left."
    return f"There are {left} {noun} left."


def favourite_answer(user_text):
    """Honest answer for "what is your favorite X?" questions.

    The model has garbled this template across three fine-tune
    rounds ("favorite subject", "favorite/es", "don't't", "diskes"
    — tested 2026-11-15), and in a conversation it sometimes
    searches the question instead. This answer has no topic word
    to bind wrong: no favourites, full stop. Only fires when the
    question is about the model's own favourites, so "What is the
    favorite color of the French flag?" is untouched.
    """
    text = user_text.strip().lower()
    if "favo" not in text:
        return None
    if ("your favo" in text or "do you have a favo" in text
            or "like best" in text):
        return ("I don't have favorites. I'm a program, so I don't "
                "have likes or dislikes.")
    return None


_LANGUAGES = {
    # word for "hello" and "thank you" in each language. The model
    # learned the TEMPLATE ("In {language}, hello is '{word}'.")
    # but binds the wrong language and word in conversation
    # ("In Japanph, hello is 'as mph'.", "In Japan miles, hello is
    # 'Ophn." — tested 2026-11-15, even in isolation). A lookup
    # table is exact; the model answers everything else.
    "german": ("Hallo", "Danke"),
    "japanese": ("Konnichiwa", "Arigatou"),
    "french": ("Bonjour", "Merci"),
    "spanish": ("Hola", "Gracias"),
    "italian": ("Ciao", "Grazie"),
    "portuguese": ("Ola", "Obrigado"),
    "dutch": ("Hallo", "Dank je"),
    "russian": ("Privyet", "Spasibo"),
    "chinese": ("Ni hao", "Xie xie"),
    "korean": ("Annyeonghaseyo", "Kamsahamnida"),
    "arabic": ("As-salaam alaykum", "Shukran"),
    "hindi": ("Namaste", "Dhanyavaad"),
}


def language_answer(user_text):
    """Exact answer for "how do you say hello/thank you in X?", or None."""
    text = user_text.strip().lower()
    for name, (hello, thanks) in _LANGUAGES.items():
        if name not in text:
            continue
        if "thank" in text or "thanks" in text:
            return f"In {name.capitalize()}, thank you is '{thanks}'."
        if ("hello" in text or "hi" in text or "greet" in text):
            return f"In {name.capitalize()}, hello is '{hello}'."
    return None


_META_REPLIES = [
    # Frustration / meta inputs. The model answers these with a
    # greeting or garbage in conversation ("Hello miles. I'm JAI.",
    # "Hello!" for "stop saying the same thing!!!" — tested
    # 2026-11-15), so answer them exactly, like favourites.
    ("that is not what i asked", "Sorry — I got that wrong. Could you ask the question again?"),
    ("that is not what you asked", "Sorry — I got that wrong. Could you ask the question again?"),
    ("that is not what I asked", "Sorry — I got that wrong. Could you ask the question again?"),
    ("that's wrong", "Sorry — I got that one wrong. What should the answer be?"),
    ("that is wrong", "Sorry — I got that one wrong. What should the answer be?"),
    ("you're not listening", "Sorry about that. Could you ask the question again?"),
    ("you are not listening", "Sorry about that. Could you ask the question again?"),
    ("shut up", "Okay, I'll keep it short. What would you like to ask?"),
    ("be quiet", "Okay, I'll keep it short. What would you like to ask?"),
    ("stop saying the same thing", "Sorry about that. What would you like to ask?"),
    ("stop syaing the same thing", "Sorry about that. What would you like to ask?"),
    # From the user's 2026-11-19 log: "why do you keep responding
    # with close the mph!!!" and "really we are talking about '...
    # and Make me a python Program!' thats lame!" both garbled.
    ("why do you keep", "Sorry — I got that wrong. Could you ask the question again?"),
    ("lame", "Sorry about that. What would you like to ask?"),
    ("close the mph", "Sorry — I got that wrong. Could you ask the question again?"),
    # "what speak like grok or chatgpt not crapgpt!" — the user
    # wants it to sound like a big model. Be honest: it can't, it
    # is a small from-scratch model, but it will try to answer
    # clearly.
    ("grok", "I'm JAI, a small model — I can't sound like Grok or ChatGPT, but I'll do my best to answer clearly. What would you like to ask?"),
    ("chatgpt", "I'm JAI, a small model — I can't sound like Grok or ChatGPT, but I'll do my best to answer clearly. What would you like to ask?"),
    ("crapgpt", "I'm JAI, a small model — I can't sound like Grok or ChatGPT, but I'll do my best to answer clearly. What would you like to ask?"),
]


def meta_answer(user_text):
    """Exact reply for a frustrated / meta input, or None."""
    text = user_text.strip().lower()
    for phrase, reply in _META_REPLIES:
        if phrase in text:
            return reply
    if "what the heck are you talking about" in text:
        return "Sorry, I lost track. Could you ask the question again?"
    if "what are you talking about" in text:
        return "Sorry, I lost track. Could you ask the question again?"
    # Opinion questions the model answers with the favourites
    # template: "what is the worst thing that ever happened to the
    # U.S.?" came back as "I don't have a favoritekes..." (2026-11-19).
    if "worst thing" in text or "best thing" in text:
        return ("I don't have opinions about that — I'm a program, "
                "so I can't judge what's best or worst.")
    # A bare "no" / "nope" / "nah" ("no!!" in the 2026-11-19 log)
    # garbles; exact match only, so "know" never triggers it.
    if text.strip().rstrip("!").strip() in ("no", "nope", "nah"):
        return "Okay. What would you like to ask?"
    # A bare interjection ("what!" in the 2026-11-19 log) garbles
    # into "They close the mph, so Iph citizensph..." — the model
    # has nothing to answer. Ask for a full question. Exact match
    # only, so "what is the capital of France?" is untouched.
    if text.strip().rstrip("!?").strip() in ("what", "huh", "why",
                                              "really", "ok", "okay",
                                              "lol", "hmm", "hey"):
        return ("Could you ask that as a full question? I'm not "
                "sure what you mean.")
    return None


def recap_answer(user_text, question_log):
    """Summarise what the conversation has been about, from the log.

    The model garbles recaps in conversation ("We were talking
    about what is the answer to know: what does not make its own
    light. It reflects sunlight towards Earth." — tested
    2026-11-15). The log is exact: list the last few user
    questions. Only fires for "what are WE talking about?" — the
    "what are YOU talking about?" form is handled by meta_answer.
    The log (not the 2-turn model history) is used so the recap
    covers the whole conversation, not just the last 2 turns.
    """
    text = user_text.strip().lower()
    if ("what are we talking about" not in text
            and "what were we talking about" not in text):
        return None
    questions = []
    seen_q = set()
    for user_q in reversed(question_log):
        if user_q.strip().lower() == text:
            continue
        q = user_q.strip().rstrip("?").strip()
        # Dedupe case-insensitively: the same turn can be stored
        # once raw and once normalised ("ok what is..." / "Ok what
        # is...") — without this the recap listed it twice
        # (2026-11-15). Display with a capital first letter.
        if q and q.lower() not in seen_q:
            seen_q.add(q.lower())
            questions.append(q[:1].upper() + q[1:] if q else q)
        if len(questions) == 3:
            break
    if not questions:
        return "We haven't talked about anything yet. What would you like to ask?"
    if len(questions) == 1:
        return f"We were talking about {questions[0]}."
    return ("We were talking about " + ", ".join(questions[:-1])
            + ", and " + questions[-1] + ".")


_CIVICS = [
    # Simple civics questions with fixed answers. The model was
    # trained on these across THREE fine-tune rounds (rounds 8, 9,
    # 10 — 20 phrasings of the elections question alone) and still
    # answers "why do we have elections?" with a biology definition
    # ("To put it simply, muscles contract, which moves the body."
    # — tested 2026-11-15, even in isolation). Its "why do we
    # have..." prior is a science definition and the small model
    # cannot override it. So these are answered exactly, like the
    # calculator and the language table. The model answers all
    # other civics questions (redistricting, swing states, ...).
    (("why do we have elections", "why do we hold elections",
      "what are elections for", "why do countries have elections",
      "what is the point of elections", "why do we need elections",
      "why does a country hold elections",
      "what is the purpose of elections",
      "why do people have elections", "why are there elections",
      "why do democracies have elections",
      "what are elections meant to do"),
     "Elections let citizens choose their leaders. People vote for "
     "the person they want in office, and the winner takes the job."),
    (("why do we vote", "why should people vote",
      "what is voting for", "why is voting important",
      "what is the point of voting", "why do citizens vote"),
     "Voting is how citizens have a say in how the country is run. "
     "Each vote helps choose the leaders."),
    (("what is democracy", "what does democracy mean",
      "what is a democracy", "how does democracy work"),
     "A democracy is a system of government where citizens vote to "
     "choose their leaders."),
    (("what does congress do", "what is congress for",
      "what is the job of congress", "what does the us congress do"),
     "Congress makes the laws of the United States. It has two "
     "parts: the Senate and the House of Representatives."),
    (("what is the constitution", "what does the constitution do",
      "why do we have a constitution", "what is the us constitution"),
     "The Constitution is the supreme law of the United States. It "
     "sets up the government and protects citizens' rights."),
    (("why do we pay taxes", "what are taxes for",
      "why do people pay taxes", "what do taxes pay for"),
     "Taxes pay for public services like roads, schools, police, "
     "and the military."),
    (("what is the supreme court", "what does the supreme court do",
      "what is the highest court in the us",
      "what is the job of the supreme court"),
     "The Supreme Court is the highest court in the United States. "
     "It decides whether laws follow the Constitution."),
    (("how often do we elect a president",
      "how long is a president's term",
      "how many years is a presidential term",
      "how long does a president serve"),
     "The United States elects a president every four years."),
    # The branches answer garbled in conversation ("The three
    # branches hours. I'm it helps citizens have a gap on the
    # internet." — 2026-11-15) even though it is correct fresh:
    # the same question gives different answers depending on the
    # history, so it is answered exactly too.
    (("how many branches of government are there",
      "what are the three branches of government",
      "how many branches does the government have",
      "what are the branches of government"),
     "The three branches are the legislative branch, the executive "
     "branch, and the judicial branch."),
]


def civics_answer(user_text):
    """Exact answer for a simple civics question, or None."""
    text = user_text.strip().lower()
    for phrases, answer in _CIVICS:
        if any(p in text for p in phrases):
            return answer
    return None


_SCIENCE = [
    # Science explanations the model knows in isolation but loses
    # in conversation: after a civics turn, "why do we have
    # seasons?" came out as "We have 128 hours in a year. Each
    # their leaders has two parts of the Senate..." — civics
    # fragments blended into the science answer (tested
    # 2026-11-15). Exact match only (so "why do we have seasons
    # on Mars?" does NOT get the Earth answer).
    (("why is the sky blue", "why is the sky blue sometimes",
      "why is the sky blue on a clear day",
      "why does the sky look blue",
      "why is the sky blue in the daytime"),
     "Air molecules scatter shorter wavelengths of sunlight more "
     "strongly than longer wavelengths, so the sky looks blue."),
    (("why is the grass green", "why is grass green",
      "why would the grass be green"),
     "Grass is green because of chlorophyll, a pigment in its "
     "leaves that absorbs sunlight for photosynthesis and reflects "
     "green light."),
    (("why do we have seasons", "why does the earth have seasons",
      "what causes the seasons"),
     "We have seasons because the Earth's axis is tilted. As the "
     "Earth orbits the Sun, different parts get more direct "
     "sunlight at different times of year."),
    (("what is photosynthesis",),
     "Photosynthesis is how plants make food using sunlight, water, "
     "and carbon dioxide. Chlorophyll in the leaves captures the "
     "sunlight."),
]


def science_answer(user_text):
    """Exact answer for a known science question, or None."""
    text = user_text.strip().lower().rstrip("?").strip()
    for phrases, answer in _SCIENCE:
        if text in phrases:
            return answer
    return None


_CAPITALS = {
    # Capitals the model knows fresh but garbles in a messy
    # conversation — "what is the capital of the US?" came back as
    # "The capital of ask has 29 days." after two garbled turns
    # (2026-11-19). Exact lookup, like the language table.
    "us": "Washington, D.C.", "usa": "Washington, D.C.",
    "america": "Washington, D.C.", "united states": "Washington, D.C.",
    "france": "Paris", "germany": "Berlin", "uk": "London",
    "england": "London", "britain": "London",
    "united kingdom": "London", "canada": "Ottawa",
    "mexico": "Mexico City", "brazil": "Brasilia",
    "argentina": "Buenos Aires", "italy": "Rome", "spain": "Madrid",
    "portugal": "Lisbon", "netherlands": "Amsterdam",
    "belgium": "Brussels", "switzerland": "Bern", "austria": "Vienna",
    "poland": "Warsaw", "russia": "Moscow", "ukraine": "Kyiv",
    "greece": "Athens", "turkey": "Ankara", "egypt": "Cairo",
    "india": "New Delhi", "china": "Beijing", "japan": "Tokyo",
    "korea": "Seoul", "south korea": "Seoul",
    "australia": "Canberra", "new zealand": "Wellington",
    "south africa": "Pretoria", "nigeria": "Abuja",
    "kenya": "Nairobi", "morocco": "Rabat", "israel": "Jerusalem",
    "iran": "Tehran", "iraq": "Baghdad",
    "saudi arabia": "Riyadh", "thailand": "Bangkok",
    "vietnam": "Hanoi", "indonesia": "Jakarta",
    "philippines": "Manila", "pakistan": "Islamabad",
    "bangladesh": "Dhaka", "ireland": "Dublin",
    "scotland": "Edinburgh", "wales": "Cardiff",
    "norway": "Oslo", "sweden": "Stockholm", "denmark": "Copenhagen",
    "finland": "Helsinki", "iceland": "Reykjavik",
    "ohio": "Columbus", "texas": "Austin", "california": "Sacramento",
    "new york": "Albany", "florida": "Tallahassee",
    "illinois": "Springfield",
}


def capital_answer(user_text):
    """Exact answer for "what is the capital of X?", or None."""
    text = user_text.strip().lower()
    if "capital" not in text:
        return None
    m = re.search(r"capital of (?:the )?(.+?)\??$", text)
    if not m:
        return None
    place = m.group(1).strip()
    # Longest match first ("united states" beats "states").
    for name in sorted(_CAPITALS, key=len, reverse=True):
        if place == name or place.startswith(name + " "):
            # Display the matched name, cased properly: "us" ->
            # "US" (not "Us"), "united states" -> "United States".
            display = name.upper() if len(name) <= 3 else name.title()
            val = _CAPITALS[name]
            # "Washington, D.C." already ends with a period — do
            # not add another ("D.C.." — 2026-11-19).
            suffix = "" if val.endswith(".") else "."
            return f"The capital of {display} is {val}{suffix}"
    return None


def program_answer(user_text):
    """A small example Python program for "make me a python program".

    The model cannot write a program on demand — "Make me a python
    program!" came back as "A dha, so x = one small area..." (2026-11-19).
    Give a real, runnable example instead of garbage. Only fires
    for a bare request with no specific task ("write a program that
    sorts a list" is left to the model, which has code examples in
    its dataset).
    """
    text = user_text.strip().lower().rstrip("!").strip()
    if text in ("make me a python program", "write me a python program",
                "make a python program", "write a python program",
                "give me a python program", "make me a program",
                "write me a program"):
        return ("Here is a simple Python program:\n\n"
                "def greet(name):\n"
                "    print('Hello, ' + name + '!')\n\n"
                "greet('World')\n\n"
                "It prints: Hello, World!")
    return None


# --------------------------------------------------
# Search triggering (current: search more, with guards)
# --------------------------------------------------
# The model is supposed to emit SEARCH: for current facts, but
# in a messy conversation it sometimes answers directly with
# garbage instead — "who won the last super bowl?" came back as
# "They close the mph, so I don't have likes or gapkes."
# (2026-11-19), even though it searches correctly in a clean
# context. _force_search() is the deterministic safety net: it
# decides from the QUESTION alone, before the model runs.
#
# Order matters, and is the whole design:
#   1. An explicit request to search always searches.
#   2. Hard guards never search: creative writing, math,
#      emotional support, exact-instruction following, language
#      lookups and capitals (exact tables handle those). This is
#      what stops "write a haiku about rain today" from becoming
#      a weather search just because it contains rain + today.
#   3. Strong current-fact patterns always search (officeholders,
#      winners/champions/CEOs, population, prices/stocks, scores,
#      news/elections, weather forecasts, ages, next events).
#   4. Timeless-definition / why / how-does-it-work questions
#      never search, even with "today" or "current" in them
#      ("explain what current means" is a definition, not news).
#   5. A current-time marker (current/latest/today/yesterday/
#      this year/right now/...) on a factual wh-question searches.
# Anything else is left to the model, which may still emit
# SEARCH: itself, plus the confidence fallback in main().

# First-token probability below this counts as "the model does
# not know how to start this answer". Deliberately very low: a
# small model's first token is often a generic "The"/"I" with
# fairly high probability even when the rest garbles, so a
# higher threshold would search almost every factual question.
# Tune here if the fallback over- or under-fires in real chats.
_FIRST_TOKEN_CONFIDENCE_THRESHOLD = 0.03


def _explicit_search_request(text):
    """True if the user explicitly asked us to search the web."""
    if re.match(r"(please\s+)?(can you\s+|could you\s+|would you\s+)?"
                r"(search|look up|google)\b", text):
        return True
    if re.search(r"\b(search|look up)\s+(the\s+)?(web|internet|online)\b",
                 text):
        return True
    if re.search(r"\b(google|look)\s+(it|that|this)\s+up\b", text):
        return True
    if re.search(r"\bgoogle\s+(it|that|this)\b", text):
        return True
    return False


def _search_guard(text):
    """True if this must NOT force a search, whatever words it has.

    Creative, math, emotional-support, exact-instruction,
    language-lookup and capital questions. Exact-answer tables
    and the calculator run before _force_search() in main(), but
    the guard also protects the confidence fallback and keeps
    _force_search() correct when tested on its own.
    """
    # Creative writing: an imperative to make/tell/sing a piece.
    # The noun alone is not enough ("who wrote the latest song
    # by ...?" is factual and may search); the request shape is.
    if re.search(r"\b(write|make|create|compose|tell|give|sing|"
                 r"come up with)\b[^?.!]*\b(haiku|poem|poetry|story|"
                 r"joke|song|rap|rhyme|limerick|essay)\b", text):
        return True
    if re.match(r"(sing|write|tell|make|compose)\b", text) and \
            re.search(r"\b(haiku|poem|story|joke|song)\b", text):
        return True
    # Code/program requests are instruction following, not facts.
    if re.search(r"\b(write|make|create|give)\b[^?.!]*\b(program|"
                 r"code|function|script)\b", text):
        return True
    # Math: pure arithmetic, equations, percentages, roots.
    # (Prices are not math: "what is the price of ..." has no
    # operator and is caught by the strong triggers below.)
    if re.search(r"\b(square root of|sqrt\s*\(|solve for x|"
                 r"\d+\s*%\s*of\s*\d+|\d+\s*(plus|minus|times|"
                 r"divided by)\s*\d+)", text):
        return True
    if re.match(r"(what is|what's|calculate|compute|solve|"
                r"how much is)\s+[\d\s\.\+\-\*/x\(\)%=\^]+\??$", text):
        return True
    if re.search(r"\bnext number in (the )?sequence\b", text):
        return True
    # Emotional support: first-person feeling / asking for help
    # coping. "Latest treatment for depression" is NOT this (no
    # first-person feeling) and may still search.
    if re.search(r"\b(i feel|i'm feeling|i am feeling|i'm|i am)\s+"
                 r"(so\s+|really\s+|very\s+)?(sad|anxious|depressed|"
                 r"lonely|stressed|scared|angry|upset|overwhelmed|"
                 r"hopeless|miserable|unhappy)\b", text):
        return True
    if re.search(r"\b(help me calm down|i need (some )?support|"
                 r"i can't cope|i feel like crying)\b", text):
        return True
    # Exact-instruction following: the answer format is the
    # point, searching would break it. "Exactly" only counts
    # with an instruction verb, so "exactly how many people
    # live in France?" (population) still searches.
    if re.search(r"\b(repeat after me|repeat exactly|say exactly|"
                 r"write exactly|list exactly|answer exactly|"
                 r"in one word|one word only|only one word|"
                 r"respond with only|answer with only|just say|"
                 r"spell the word|spell out)\b", text):
        return True
    if re.match(r"(repeat|say|write|list)\b[^?.!]*\bexactly\b", text):
        return True
    # Language lookups and capitals have exact tables in main().
    if re.search(r"\bhow do you say\b", text):
        return True
    if re.search(r"\bcapital of\b", text):
        return True
    return False


def _strong_search_trigger(text):
    """Current-fact patterns that always search (after guards)."""
    # Winners, champions, officeholders, CEOs — present tense.
    # "Who WAS the first president..." is history and must not
    # match, so these require "who is" / a current marker.
    if re.search(r"\bwho (won|wins|is winning)\b", text):
        return True
    # Up to two adjectives may sit before the role ("world chess
    # champion", "current prime minister"), but historical
    # markers may not: "who is the first/former president" is a
    # history question, not a current-officeholder one.
    if re.search(r"\bwho is (the\s+)?(current\s+|new\s+)?"
                 r"(?!first\b|former\b|previous\b|last\b)"
                 r"(\w+\s+){0,2}?"
                 r"(president|prime minister|governor|king|queen|"
                 r"leader|mayor|senator|ceo|chief executive|"
                 r"champion|winner|head|chairman|chairwoman|"
                 r"manager|coach|captain)\b", text):
        return True
    if re.search(r"\bwho is the new\b", text):
        return True
    # Possessive / loose forms the pattern above misses:
    # "who is Apple's CEO?", "who is in charge as governor?"
    if re.search(r"\bwho is (?![^?.!]*\b(first|former|previous)\b)"
                 r"[^?.!]*\b(ceo|chief executive|champion|winner|"
                 r"president|prime minister|governor)\b", text):
        return True
    # "President of France?"-style fragments only search with a
    # present-tense marker. Bare "who" is not enough: "who was
    # the first president of ..." contains both who and
    # "president of" and is history.
    if re.search(r"\b(ceo|chief executive|president|champion|"
                 r"winner) of\b", text) and \
            re.search(r"\b(who is|current|now|today|latest)\b", text):
        return True
    if re.search(r"\bwho (runs|leads|owns)\s+(the\s+)?"
                 r"(company|team|club)?\s*\w+", text) and \
            re.search(r"\b(now|currently|today)\b", text):
        return True
    # Population changes; the model cannot know it reliably.
    if re.search(r"\b(population of|how many people (live|are) in|"
                 r"how many residents)\b", text):
        return True
    # Prices, stocks, exchange rates.
    if re.search(r"\b(price of|stock price|share price|"
                 r"how much does .+ cost|exchange rate|"
                 r"stock market|shares of)\b", text):
        return True
    if re.search(r"\b(bitcoin|ethereum|crypto|gold|oil|gas) price\b",
                 text):
        return True
    # Scores and results.
    if re.search(r"\b(final score|score of|game score|match result|"
                 r"standings|did .+ win)\b", text):
        return True
    # News and elections.
    if re.search(r"\b(latest news|news today|breaking news|"
                 r"headlines|election results?|poll results?|"
                 r"who won the election|latest update on|"
                 r"what happened (in the news|today|yesterday))\b",
                 text):
        return True
    if re.search(r"\bwhen is the (next|upcoming) election\b", text):
        return True
    # Weather FORECAST / current conditions only. A bare weather
    # word is not enough: "why does it rain?" is science and
    # "haiku about rain" is creative (guarded above). Require a
    # forecast shape: weather/forecast/temperature as the topic,
    # or will/is it + condition, or condition + time marker.
    if re.search(r"\b(weather|forecast|temperature)\b", text) and \
            re.search(r"\b(what|how|will|is|today|tomorrow|tonight|"
                      r"this weekend|right now|currently|in)\b", text) and \
            not re.match(r"(why|how does|explain)\b", text):
        return True
    if re.search(r"\b(will it|is it going to|is it)\s+"
                 r"(rain|snow|be sunny|be cloudy|be hot|be cold|"
                 r"raining|snowing|sunny|cloudy)\b", text):
        return True
    if re.search(r"\bhow (hot|cold|warm) is it\b", text):
        return True
    # Ages change every year (but the Earth/universe do not
    # need a search, and "how old are you" is about JAI).
    if re.search(r"\bhow old is\b", text) and \
            not re.search(r"\bhow old is (the earth|the universe|"
                          r"the sun|the moon|you|jai)\b", text):
        return True
    # Upcoming / next events and releases have moving dates.
    if re.search(r"\bwhen (is|does|will)\b[^?.!]*\b(next|upcoming|"
                 r"come out|released|release date)\b", text):
        return True
    if re.search(r"\brelease date (of|for)\b", text):
        return True
    return False


def _timeless_guard(text):
    """Definitions and explanations that never need a search.

    Checked AFTER strong triggers, so "what is the population
    of Ohio?" still searches, but BEFORE the generic
    current/latest rule, so "explain what current means" and
    "why is the sky blue today?" do not.
    """
    if re.search(r"\b(what does|what do)\b[^?.!]*\bmean\b", text):
        return True
    if re.match(r"(define|explain|describe)\b", text):
        return True
    if re.match(r"(why|how does|how do|how is|how are)\b", text):
        return True
    if re.match(r"(what is|what's|what are)\s+(a|an|the)?\s*"
                r"[a-z]+(\s+[a-z]+){0,2}\??$", text) and \
            not re.search(r"\b(current|latest|new|today|now)\b", text):
        return True
    return False


def _force_search(user_text):
    """True if this question must search before the model answers.

    See the ordering comment above _explicit_search_request.
    The query sent is still the user's own question (cleaned by
    _clean_search_query), so the answer comes from the page.
    """
    text = re.sub(r"\s+", " ", user_text.strip().lower())
    if not text:
        return False
    if _explicit_search_request(text):
        return True
    if _search_guard(text):
        return False
    if _strong_search_trigger(text):
        return True
    if _timeless_guard(text):
        return False
    # Generic current-fact rule: a time marker on a factual
    # wh-question. "What is the latest version of Python?",
    # "Who is in charge right now?", "What happened this year?"
    # The wh requirement stops statements and requests with a
    # stray "today" from searching.
    if re.search(r"\b(current|currently|latest|newest|today|"
                 r"yesterday|tonight|this year|this week|"
                 r"this month|right now|at the moment|recently|"
                 r"last night)\b", text) and \
            re.match(r"(who|what|when|where|which|how many|"
                      r"how much|how old|is|are|did|does|has|have)\b",
                     text):
        return True
    return False


def _is_factual_wh_question(user_text):
    """Factual wh-question shape, for the confidence fallback.

    Why/how-does explanations are excluded: those are timeless
    and a low-confidence start there should not become a web
    search. Creative/math/emotional/instruction inputs are
    excluded by _search_guard at the call site.
    """
    text = re.sub(r"\s+", " ", user_text.strip().lower())
    return bool(re.match(
        r"(who|what|when|where|which|how many|how much|how old|"
        r"tell me about|give me facts about)\b", text))


def _should_search_fallback(user_text, answer, stats):
    """Search instead of printing an empty/degenerate/guessed answer.

    Only for factual wh-questions that were not already forced
    to search and are not guarded (creative, math, emotional,
    exact-instruction...). A model-emitted SEARCH: is handled by
    the caller before this is consulted, and the calculator /
    exact-table paths never reach here.
    """
    text = re.sub(r"\s+", " ", user_text.strip().lower())
    if _search_guard(text) or _timeless_guard(text):
        return False
    if not _is_factual_wh_question(user_text):
        return False
    if not answer or not answer.strip():
        return True
    if _is_degenerate(answer):
        return True
    prob = (stats or {}).get("first_token_prob")
    if prob is not None and prob < _FIRST_TOKEN_CONFIDENCE_THRESHOLD:
        return True
    return False


def _force_search_self_test():
    """Trigger cases for _force_search; returns (passed, total, failures).

    Run with `python chat.py --self-test-search`. No model is
    loaded: importing chat.py is lazy by design (fix 1).
    """
    cases = [
        # --- must search ---
        ("Who won the last Super Bowl?", True),
        ("Who is the president of France?", True),
        ("Who is the CEO of Apple?", True),
        ("Who is Apple's CEO?", True),
        ("Who is the world chess champion?", True),
        ("What is the population of Ohio?", True),
        ("How many people live in Tokyo?", True),
        ("What is the price of bitcoin today?", True),
        ("What is Apple's stock price?", True),
        ("What was the score of the game last night?", True),
        ("What is the latest news today?", True),
        ("Who won the election yesterday?", True),
        ("What are the election results?", True),
        ("What is the weather today in Toledo?", True),
        ("Will it rain tomorrow in Toledo?", True),
        ("Search for the latest iPhone release date", True),
        ("Look up who won the World Cup", True),
        ("Google the current prime minister of Canada", True),
        ("What is the latest version of Python?", True),
        ("Who is the new governor of Ohio?", True),
        ("When is the next World Cup?", True),
        ("How old is Taylor Swift?", True),
        ("What happened in the news yesterday?", True),
        # --- must NOT search ---
        ("Write a haiku about rain today", False),
        ("Write a poem about the current president", False),
        ("Tell me a joke about today's news", False),
        ("Write a story about a stock trader today", False),
        ("Sing a song about rain", False),
        ("Make me a python program today", False),
        ("What is 15% of 200?", False),
        ("Solve for x, 3 + .5x = 9", False),
        ("What is photosynthesis?", False),
        ("Explain what current means", False),
        ("What does latest mean?", False),
        ("Why is the sky blue today?", False),
        ("I feel sad today", False),
        ("I'm anxious about the news today", False),
        ("Repeat exactly: the weather today", False),
        ("Answer in one word: what is the capital of France?", False),
        ("List exactly three colors", False),
        ("What is the capital of France?", False),
        ("How do you say hello in German today?", False),
        ("Who was the first president of the United States?", False),
        ("What is a haiku?", False),
    ]
    failures = []
    for question, expected in cases:
        got = _force_search(question)
        if got != expected:
            failures.append((question, expected, got))
    passed = len(cases) - len(failures)
    print(f"_force_search self-test: {passed}/{len(cases)} passed")
    for question, expected, got in failures:
        print(f"  FAIL: {question!r} expected search={expected}, got {got}")
    return passed, len(cases), failures


def try_calculator(user_text):
    """Return an exact answer for a direct arithmetic question, or None."""
    # Algebra first: an equation must not fall through to the
    # plain arithmetic patterns below.
    algebra = solve_linear(user_text)
    if algebra is not None:
        return algebra
    meeting = solve_meeting_time(user_text)
    if meeting is not None:
        return meeting
    prob = solve_draw_probability(user_text)
    if prob is not None:
        return prob
    word = solve_word_problem(user_text)
    if word is not None:
        return word
    text = user_text.strip().lower()
    # Square root: "what is the square root of 49?" was searched
    # and answered with a Wikipedia article about square-root
    # algorithms instead of the number 7 (2026-11-19). Exact here.
    m = _re_calc.search(r"square root of\s+(\d+(?:\.\d+)?)", text)
    if m:
        import math
        n = float(m.group(1))
        root = math.sqrt(n)
        root_str = _fmt_num(root) if root == int(root) else f"{root:.2f}"
        return f"The square root of {_fmt_num(n)} is {root_str}."
    m = _re_calc.search(r"sqrt\s*\(\s*(\d+(?:\.\d+)?)\s*\)", text)
    if m:
        import math
        n = float(m.group(1))
        root = math.sqrt(n)
        root_str = _fmt_num(root) if root == int(root) else f"{root:.2f}"
        return f"The square root of {_fmt_num(n)} is {root_str}."
    m = _re_calc.search(r"(\d+)\s*(?:\+|plus)\s*(\d+)", text)
    if m and ("what is" in text or "calculate" in text or "add" in text or "+" in text):
        a, b = int(m.group(1)), int(m.group(2))
        return f"{a} plus {b} is {a + b}."
    m = _re_calc.search(r"subtract\s+(\d+)\s+from\s+(\d+)", text)
    if m:
        b, a = int(m.group(1)), int(m.group(2))
        return f"{a} minus {b} is {a - b}."
    m = _re_calc.search(r"(\d+)\s*(?:-|minus)\s*(\d+)", text)
    if m and ("what is" in text or "calculate" in text or "-" in text):
        a, b = int(m.group(1)), int(m.group(2))
        return f"{a} minus {b} is {a - b}."
    m = _re_calc.search(r"(\d+)\s*(?:\*|x|times|multiplied by)\s*(\d+)", text)
    if m and ("what is" in text or "calculate" in text or "multipl" in text or "times" in text or "*" in text or " x " in text):
        a, b = int(m.group(1)), int(m.group(2))
        return f"{a} multiplied by {b} is {a * b}."
    m = _re_calc.search(r"(\d+)\s*(?:/|divided by)\s*(\d+)", text)
    if m and ("what is" in text or "calculate" in text or "divid" in text or "/" in text):
        a, b = int(m.group(1)), int(m.group(2))
        if b == 0:
            return "You cannot divide by zero."
        if a % b == 0:
            return f"{a} divided by {b} is {a // b}."
        return f"{a} divided by {b} is {a / b:.2f}."
    m = _re_calc.search(r"(\d+)\s+squared", text)
    if m:
        a = int(m.group(1))
        return f"{a} squared is {a * a}."
    m = _re_calc.search(r"(\d+)\s+cubed", text)
    if m:
        a = int(m.group(1))
        return f"{a} cubed is {a ** 3}."
    m = _re_calc.search(r"(\d+)\s*(?:%|percent)\s+of\s+(\d+)", text)
    if m:
        p, n = int(m.group(1)), int(m.group(2))
        v = n * p / 100
        return f"{p} percent of {n} is {int(v) if v == int(v) else v}."
    m = _re_calc.search(r"average of\s+([0-9,\s]+)", text)
    if m:
        vals = [int(x) for x in _re_calc.findall(r"\d+", m.group(1))]
        if len(vals) >= 2:
            return f"The average of {', '.join(map(str, vals))} is {sum(vals) / len(vals):g}."
    m = _re_calc.search(r"(\d+)\s+modulo\s+(\d+)", text)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return f"{a} modulo {b} is {a % b}."
    m = _re_calc.search(r"double\s+(\d+)", text)
    if m:
        a = int(m.group(1))
        return f"Double {a} is {a * 2}."
    m = _re_calc.search(r"half of\s+(\d+)", text)
    if m:
        a = int(m.group(1))
        return f"Half of {a} is {a // 2 if a % 2 == 0 else a / 2}."
    return None


# --------------------------------------------------
# Generation (fix 3: KV cache)
# --------------------------------------------------

STOP_TOKENS = {"<EOS>", "<USER>", "<SYSTEM>", "<ASSISTANT>", "<PAD>", "<BOS>"}


def generate(prompt, max_tokens=150, remember=True, temperature=TEMPERATURE,
             return_stats=False):
    """Generate an answer; optionally also return generation stats.

    Default return is the answer string alone, unchanged for
    existing callers (evaluate.py, gui.py, answer_from_context).
    With return_stats=True, returns (answer, stats) where stats
    has first_token_prob (softmax probability of the model's
    top first token, before temperature/top-k/top-p shaping),
    first_token_id, and generated_tokens. main() uses the
    first-token probability for the search confidence fallback.
    """
    # Normalize the question's case: the model was trained on
    # capitalized questions ("Why is..."), and a lowercase first
    # word ("why is...") makes it answer garbage — tested
    # 2026-11-15: lowercase "why is the grass green?" got
    # "Mount Kilimanjaro is the capital of Italy", capitalized got
    # the chlorophyll answer. Users type lowercase all the time, so
    # fix it here, for every caller (chat, GUI, tests).
    prompt = prompt.strip()
    prompt = re.sub(r"^([a-z])", lambda m: m.group(1).upper(), prompt, count=1)
    prompt = re.sub(r"\bi\b", "I", prompt)
    model, tokenizer, device = load_model()
    tokens = build_prompt(prompt)
    generated = []
    stats = {"first_token_prob": None, "first_token_id": None,
             "generated_tokens": 0}
    stop_ids = {
        tokenizer.word_to_id[t] for t in STOP_TOKENS if t in tokenizer.word_to_id
    }
    cache = KVCache(model.num_layers)

    with torch.inference_mode():
        # Prefill the whole prompt once.
        input_ids = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
        logits = model(input_ids, kv_cache=cache)[0, -1].float()

        for _ in range(max_tokens):
            if cache.total_len() >= MAX_CONTEXT:
                break
            # No-repeat trigram ban (earlier safety net): a small model can
            # fall into a repetition attractor ("Python Python ...")
            # that even a strong repetition penalty cannot break,
            # because the looped token's logit dwarfs the runner-up.
            # Banning any token that would complete a trigram already
            # produced forces the model off the loop.
            logits = repetition_penalty(logits, generated)
            if len(generated) >= 2:
                seen_trigrams = set()
                for i in range(len(generated) - 2):
                    seen_trigrams.add(
                        (generated[i], generated[i + 1], generated[i + 2]))
                prefix = (generated[-2], generated[-1])
                banned = {t[2] for t in seen_trigrams if t[:2] == prefix}
                for token_id in banned:
                    logits[token_id] = float("-inf")
            if stats["first_token_prob"] is None:
                # Confidence in how to START the answer, from the
                # raw distribution (repetition penalty is a no-op
                # on token 0 and there are no trigrams yet, so
                # this is the model's own first-token belief).
                # Recorded even if the top token is a stop token:
                # an immediate <EOS> is an empty answer, which
                # the caller treats as a search fallback anyway.
                probs = F.softmax(logits.float(), dim=-1)
                top_prob, top_id = torch.max(probs, dim=-1)
                stats["first_token_prob"] = float(top_prob.item())
                stats["first_token_id"] = int(top_id.item())
            next_token = sample(logits, temperature=temperature)
            if next_token in stop_ids:
                break
            generated.append(next_token)
            # Same-token runaway guard: stop instead of looping forever
            # if the model repeats one token 6 times in a row.
            if (len(generated) >= 6
                    and len(set(generated[-6:])) == 1):
                break
            tokens.append(next_token)
            # Feed only the new token; the cache holds the rest.
            input_ids = torch.tensor([[next_token]], dtype=torch.long, device=device)
            logits = model(input_ids, kv_cache=cache)[0, -1].float()

    response = tokenizer.decode(generated).strip()
    stats["generated_tokens"] = len(generated)
    if remember and not _is_degenerate(response):
        # Never store a degenerate answer in history: a looped reply
        # fed back in as context poisons every following answer.
        conversation.append((prompt, response))
        if len(conversation) > MAX_HISTORY_TURNS:
            del conversation[:-MAX_HISTORY_TURNS]
    if return_stats:
        return response, stats
    return response


def _is_degenerate(response):
    """True if one word dominates the reply (a repetition loop)."""
    words = response.split()
    if len(words) < 6:
        return False
    most_common = max(words.count(w) for w in set(words))
    return most_common / len(words) > 0.6


# --------------------------------------------------
# Chat loop
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Chat with JAI")
    parser.add_argument("--model", default=SAVE_MODEL)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=150)
    parser.add_argument("--no-search", action="store_true",
                        help="Do not use internet search, even for SEARCH: replies")
    parser.add_argument("--self-test-search", action="store_true",
                        help="Run the _force_search trigger cases and exit "
                             "(no model is loaded)")
    args = parser.parse_args()

    if args.self_test_search:
        _force_search_self_test()
        return

    # Load once up front so a missing checkpoint fails fast, clearly.
    load_model(args.model)
    print("JAI ready. Type 'quit' to exit.")

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if user_text.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        if not user_text:
            continue
        # Inputs with no letters at all ("!", "????") are not a
        # question: the model used to answer them with a greeting
        # ("Hello!") and then stay stuck in greeting mode. Ask for
        # a real question instead of calling the model.
        if not re.search(r"[A-Za-z]", user_text):
            print("\nJAI: Could you type that as a question? "
                  "I'm not sure what you mean.")
            continue

        # Log the question for the recap (see question_log above).
        # The recap question itself is not logged — it is not a
        # topic. Capped at 10 so the list stays short.
        if ("what are we talking about" not in user_text.lower()
                and "what were we talking about" not in user_text.lower()):
            question_log.append(user_text)
            del question_log[:-10]

        # Exact arithmetic first (see try_calculator). This is a
        # tool, like search — the model still answers everything else.
        calc_answer = try_calculator(user_text)
        if calc_answer is not None:
            # Do NOT put calculator turns in history: the model was
            # trained on single Q/A pairs, and number-heavy history
            # confuses it on the next question (tested: it answered
            # "The capital of0 is bigger than 10." after two sums).
            print("\nJAI:", calc_answer)
            continue

        # Favourites: same treatment as the calculator. The model
        # garbles this template and sometimes searches it, so answer
        # it exactly and keep it out of history.
        fav_answer = favourite_answer(user_text)
        if fav_answer is not None:
            print("\nJAI:", fav_answer)
            continue

        # Languages, meta/frustration, and recaps: same treatment.
        # The model binds the wrong language/word ("In Japanph,
        # hello is 'as mph'."), greets frustrated inputs ("Hello
        # miles."), and garbles recaps — all tested 2026-11-15.
        # These are exact lookups, answered directly and kept out
        # of history like calculator turns.
        lang_answer = language_answer(user_text)
        if lang_answer is not None:
            print("\nJAI:", lang_answer)
            continue
        civ_answer = civics_answer(user_text)
        if civ_answer is not None:
            print("\nJAI:", civ_answer)
            continue
        sci_answer = science_answer(user_text)
        if sci_answer is not None:
            print("\nJAI:", sci_answer)
            continue
        cap_answer = capital_answer(user_text)
        if cap_answer is not None:
            print("\nJAI:", cap_answer)
            continue
        prog_answer = program_answer(user_text)
        if prog_answer is not None:
            print("\nJAI:", prog_answer)
            continue
        meta = meta_answer(user_text)
        if meta is not None:
            print("\nJAI:", meta)
            continue
        recap = recap_answer(user_text, question_log)
        if recap is not None:
            print("\nJAI:", recap)
            continue

        # Some questions must search even when the model does not
        # say SEARCH: in a messy conversation it answers "who won
        # the last super bowl?" directly with garbage ("They close
        # the mph...") instead of searching. Feed it a SEARCH signal
        # directly and let the search block below do the rest.
        # Calculator / exact-table answers above never reach here,
        # so they can never be turned into searches.
        fallback_answer = ""
        if _force_search(user_text) and not args.no_search:
            answer = "SEARCH: " + user_text
        else:
            answer, gen_stats = generate(
                user_text, max_tokens=args.max_tokens,
                temperature=args.temperature, return_stats=True)
            # Confidence fallback (current): the model did not ask to
            # search, but its answer to a factual wh-question is
            # empty, degenerate, or started with a very-low-
            # confidence token — i.e. it is guessing/garbling.
            # Search instead of printing that. A model-emitted
            # SEARCH: is left alone (the block below handles it),
            # and a readable model answer is kept as
            # fallback_answer so a failed search falls back to
            # it instead of to nothing.
            if (not args.no_search
                    and not re.match(r"SEARCH:?", answer or "",
                                     flags=re.IGNORECASE)
                    and _should_search_fallback(user_text, answer,
                                                gen_stats)):
                if answer and answer.strip() \
                        and not _is_degenerate(answer):
                    fallback_answer = answer
                answer = "SEARCH: " + user_text

        # Detect a search request (fix 6: don't keep the SEARCH
        # turn in history, cap attempts, fail gracefully).
        # earlier: the model only signals THAT a search is needed. The
        # query sent is the user's own question, not the model's
        # text after "SEARCH:" — in testing the model invented
        # wrong queries ("latest news about space" for a Super
        # Bowl question). The model answers from the search text
        # in its own words, and no Title or URL is ever printed
        # (the user asked for no links — the answer is the
        # content, not a pointer).
        # Context order matters: the API text (a Wikipedia intro,
        # a weather report) is clean, so it goes first; the
        # fetched page is only a fallback. Fetching the page first
        # once returned navigation boilerplate and blanked the
        # answer (2026-11-15).
        searched = False
        for _ in range(2):
            # The colon is optional: in a messy conversation the
            # model sometimes outputs "SEARCH the gap at 8 hours."
            # (no colon, plus garbage) — the signal is still a
            # search request, and the query is the user's question
            # anyway, so whatever follows SEARCH is ignored.
            match = re.match(r"SEARCH:?", answer,
                             flags=re.IGNORECASE)
            if not match or args.no_search:
                break
            searched = True
            query = user_text.strip()
            if not query:
                break
            print(f"\nSearching: {query}")
            # Follow-up expansion: "And what about Germany?" after
            # "Who is the president of France?" means "president of
            # Germany". The bare question ("abotu germany", with the
            # user's typo) ranked a nonsense article (the Veiled
            # Prophet Parade, 2026-11-15). Borrow the topic from the
            # previous user question. This needs the previous turn in
            # history, which is why search turns are kept SHORT
            # instead of dropped.
            search_query = _expand_followup_query(query, conversation) or query
            results = search_results(search_query, max_results=5)
            if isinstance(results, str):
                # Search failed. If this search was only a
                # confidence fallback and the model did produce a
                # readable answer, print that rather than nothing;
                # otherwise say so honestly (empty/degenerate
                # model answers are never printed as fact).
                if fallback_answer:
                    answer = fallback_answer
                else:
                    answer = ("I tried to search for current information, but the "
                              f"search failed ({results}). I can't give a reliable "
                              "up-to-date answer right now — please check a "
                              "reliable source directly.")
                break
            # Weather: the body IS the answer — print it directly.
            # The model once answered a weather question with
            # "SEARCH: 4 + 3 = 135." by doing arithmetic on the
            # temperature (2026-11-15). No model call needed.
            if (results and not results[0].get("href")
                    and results[0].get("body", "").startswith("In ")):
                answer = results[0]["body"]
                break
            # Body AND fetched text, both: the body (the intro
            # extract, already fetched by search_results) usually
            # holds the answer sentence itself ("The current
            # president is Emmanuel Macron...", "The reigning
            # champions are the Seattle Seahawks..."), while the
            # fetched text adds depth (the full lead). Using the
            # fetched text ALONE broke when a fetch failed
            # transiently — the 2nd article's fetch kept dropping
            # (List of presidents, 2026-11-15) and the answer lost
            # the winner. The body is now cut at a sentence
            # boundary (see search_results), so concatenating it
            # with the fetched text can no longer fuse two
            # sentences at the cut ("winning its The 2026 FIFA
            # World Cup..." — that was a mid-sentence 1500-char
            # cut, 2026-11-15); duplicate sentences are dropped by
            # the `seen` set in sentences_from_page.
            contexts = []
            # Bodies from ALL hits (up to 5): the answer sentence
            # is often in hit 3-5 now that triggers are broader.
            # Full-page fetches only for the first two hits: each
            # fetch is another HTTPS request (rate-limit risk,
            # 2026-11-19), and the intro bodies already carry the
            # key sentences for the rest.
            for rank, result in enumerate(results[:5]):
                if result.get("body"):
                    contexts.append(result["body"])
                if rank < 2:
                    fetched = fetch_page_text(result.get("href", ""))
                    if fetched:
                        contexts.append(fetched)
            # Answer from the page's own sentences (deterministic).
            # The model's reading comprehension was tried first in
            # earlier versions, but this small model returns "" or
            # garbage on long Wikipedia text (tested 2026-11-15:
            # World Cup, France and weather all failed on ft6 and
            # ft7, even with a short context), while its
            # short-paragraph RC test still passes. Sentence
            # extraction answers the user's questions correctly;
            # the model is only a last resort when no sentence
            # matches at all.
            answer = ""
            if any(text.strip() for text in contexts):
                # "Who won..." needs ONE sentence: the second-best
                # sentence is usually an old winner ("The Dallas
                # Cowboys won two consecutive Super Bowls...") and
                # only muddies the answer (2026-11-15). Same for
                # capitals: the 2nd sentence was a WWII detour
                # ("Tours (10–13 June 1940), the city served as the
                # temporary capital...") that muddied "Paris is the
                # capital" (2026-11-19).
                # Score against the SEARCH query, not the raw user
                # question: for a follow-up ("And what abotu
                # germany?") the expanded query ("president of
                # Germany") is what the sentences must match — the
                # raw question's words ("abotu", "germany") never
                # match the Steinmeier sentence (2026-11-15).
                sq = search_query.lower()
                n = 1 if ("won" in sq or "capital" in sq) else 2
                answer = sentences_from_page(search_query, contexts,
                                             max_sentences=n)
                if not answer:
                    combined = "\n".join(text for text in contexts)
                    answer = answer_from_context(search_query, combined,
                                                max_tokens=args.max_tokens)
            if not answer:
                # Same fallback rule as a failed search: a
                # readable model answer beats an error message;
                # an empty/degenerate one does not get printed.
                answer = fallback_answer or (
                    "I searched, but I couldn't read anything useful "
                    "about that just now. Please try again in a moment.")
            break

        # Never print an empty reply (a failed page fetch once left
        # JAI saying nothing at all). If anything above produced no
        # answer, say so honestly instead of going blank.
        if not answer or not answer.strip():
            answer = ("I couldn't find a reliable answer to that just "
                      "now. Please try asking again in a moment.")

        # earlier: multi-turn memory is back ON. earlier was single-turn
        # because the model was only trained on single Q/A pairs
        # and history made answers worse. earlier trains on multi-turn
        # dialogues (follow-ups, corrections, "what are you
        # talking about?"), so past turns are now useful context.
        # build_prompt() drops the oldest turns first when the
        # 512-token window fills up.
        # SEARCH turns ARE kept, but SHORT: follow-ups ("And what
        # about Germany?") need the previous turn — dropping search
        # turns entirely broke the France → Germany chain (tested
        # 2026-11-15: the follow-up searched and got nonsense).
        # But the FULL search answer (a Wikipedia extract) poisoned
        # the next question ("how are you today?" searched right
        # after a search turn). So store only the first sentence,
        # capped at 200 chars — a normal-looking Q/A pair.
        # generate() already appended (user_text, "SEARCH: ..."),
        # so replace that entry.
        if searched:
            short = answer.split(". ")[0]
            if len(short) > 200:
                short = short[:200].rsplit(" ", 1)[0]
            if not short.endswith("."):
                short += "."
            # Compare case-insensitively: generate() stores the
            # NORMALISED prompt (first letter capitalised), while
            # user_text is the raw input — an exact match failed and
            # the search turn was APPENDED instead of replacing the
            # model's "SEARCH ..." reply, leaving both in history
            # (and the garbage SEARCH reply poisoning the next turn
            # — found 2026-11-15, it also doubled the recap).
            if (conversation
                    and conversation[-1][0].strip().lower()
                    == user_text.strip().lower()):
                conversation[-1] = (user_text, short)
            else:
                conversation.append((user_text, short))
                if len(conversation) > MAX_HISTORY_TURNS:
                    del conversation[:-MAX_HISTORY_TURNS]
        elif (conversation
                and conversation[-1][0].strip().lower()
                == user_text.strip().lower()):
            conversation[-1] = (user_text, answer)
        else:
            conversation.append((user_text, answer))
            if len(conversation) > MAX_HISTORY_TURNS:
                del conversation[:-MAX_HISTORY_TURNS]

        print("\nJAI:", answer)


if __name__ == "__main__":
    main()
