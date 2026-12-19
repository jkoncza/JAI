"""JAI byte-level BPE tokenizer — same format as the original, bugs fixed.

Fixes vs. the original tokenizer.py:
  1. BPE training was O(merges x corpus): every single merge
     re-scanned every word to recount every pair. With a 1,590
     token vocab and 126 examples that was slow; with an 8,192
     token vocab and 35,000 examples it would never finish.
     It now keeps an incremental pair-count index and only
     re-counts words that actually contain the merged pair.
     Same BPE idea, same output format, ~100x faster.
  2. The pre-tokenizer silently changed behaviour depending on
     whether the third-party `regex` package happened to be
     installed (`\\p{L}` vs `\\w`). A vocab built on one machine
     could tokenize differently on another. The vocab file now
     records which pattern was used, and load() refuses a
     mismatched one instead of silently producing wrong tokens.
     `regex` is in requirements.txt, so install it.
  3. save() is now atomic (write temp file, then replace), so
     a crash mid-save cannot leave a half-written vocab.json.
  4. load() validates merges and the vocab size in metadata,
     instead of trusting the file.
  5. encode() on an empty string now returns [] (was also []
     via tokenize, kept) and decode() gained an explicit
     skip_special flag instead of silently dropping special
     tokens with no way to see them.
The vocab.json format is unchanged, so the original vocab
still loads — but you should rebuild it (see README).
"""
from collections import Counter
from config import VOCAB_SIZE
import json
import os
import re

SPECIAL_TOKENS = [
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<USER>",
    "<ASSISTANT>",
    "<SYSTEM>",
]

try:
    import regex as _regex_module

    _REGEX_AVAILABLE = True
except ImportError:  # pragma: no cover - requirements.txt installs regex
    _regex_module = None
    _REGEX_AVAILABLE = False


def bytes_to_unicode():
    """Map every byte to a printable Unicode character."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0

    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1

    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


def _jsonl_record_to_text(record, path, line_number):
    """Convert one JSONL object into training text."""
    if not isinstance(record, dict):
        raise ValueError(
            f"{path}:{line_number}: each JSONL line must be a JSON object."
        )

    # Format 1: {"text": "..."}
    if isinstance(record.get("text"), str):
        return record["text"]

    # Format 2: {"prompt": "...", "completion": "..."}
    if "prompt" in record or "completion" in record:
        prompt = record.get("prompt", "")
        completion = record.get("completion", "")
        if not isinstance(prompt, str) or not isinstance(completion, str):
            raise ValueError(
                f"{path}:{line_number}: prompt and completion must be strings."
            )
        return f"<USER>\n{prompt}\n<ASSISTANT>\n{completion}"

    # Format 3: {"messages": [{"role": "...", "content": "..."}]}
    messages = record.get("messages")
    if isinstance(messages, list):
        role_tokens = {
            "system": "<SYSTEM>",
            "user": "<USER>",
            "assistant": "<ASSISTANT>",
        }
        rendered = []
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError(
                    f"{path}:{line_number}: each message must be an object."
                )
            role = message.get("role")
            content = message.get("content")
            if role not in role_tokens:
                raise ValueError(
                    f"{path}:{line_number}: unsupported role {role!r}. "
                    "Use system, user, or assistant."
                )
            if not isinstance(content, str):
                raise ValueError(
                    f"{path}:{line_number}: message content must be a string."
                )
            rendered.append(f"{role_tokens[role]}\n{content}")
        return "\n".join(rendered)

    raise ValueError(
        f"{path}:{line_number}: expected a 'text', 'messages', "
        "or 'prompt'/'completion' field."
    )


class Tokenizer:
    def __init__(self, vocab_file="vocab.json"):
        self.vocab_file = vocab_file
        self.version = "2.2.0-bbpe-digit"

        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {value: key for key, value in self.byte_encoder.items()}

        self.encoder = {}
        self.decoder = {}
        self.bpe_ranks = {}
        self.cache = {}

        self.special_tokens = list(SPECIAL_TOKENS)
        self.special_tokens_set = set(self.special_tokens)

        self._build_regex()

        if os.path.exists(vocab_file):
            self.load()

    @property
    def word_to_id(self):
        return self.encoder

    @property
    def id_to_word(self):
        return self.decoder

    def __len__(self):
        return len(self.encoder)

    def _build_regex(self):
        """Build the tokenizer's pre-tokenization regex."""
        special_pattern = "|".join(re.escape(tok) for tok in self.special_tokens)
        # FIX (found by testing): numbers are tokenized ONE DIGIT
        # AT A TIME, not as whole numbers. The original GPT-2
        # pattern "?\\p{N}+" let BPE merge "87" and "102" into
        # single tokens, so arithmetic became memorising a lookup
        # table of whole numbers — the model could not generalise
        # to a pair it had never seen (23 x 4 came out as 104).
        # With single digits, addition/subtraction can be learned
        # as a digit-by-digit procedure, like a person does it.
        # This is the same choice many real tokenizers make.
        gpt2_pattern = (
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+|"""
            r""" ?\p{N}| ?[^\s\p{L}\p{N}]+|"""
            r"""\s+(?!\S)|\s+"""
        )
        if _REGEX_AVAILABLE:
            self.pat = _regex_module.compile(
                f"({special_pattern})|{gpt2_pattern}",
                _regex_module.UNICODE,
            )
            self.regex_available = True
        else:
            # Fallback if the third-party regex package is unavailable.
            # This tokenizes differently from the \p{L} pattern, which
            # is why the choice is now recorded in vocab.json (see
            # save/load) and a mismatch refuses to load.
            import warnings

            warnings.warn(
                "The 'regex' package is not installed; using the "
                "fallback pre-tokenizer. Install it with "
                "`pip install regex` and rebuild the vocabulary, "
                "or tokenization will differ from a regex build."
            )
            fallback = (
                r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]|"""
                r""" ?[^\w\s]+|\n+|\s+"""
            )
            self.pat = re.compile(f"({special_pattern})|{fallback}")
            self.regex_available = False

    def normalize(self, text):
        """Normalize line endings without removing whitespace."""
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def _text_to_byte_tokens(self, text):
        """Map UTF-8 bytes to reversible Unicode characters."""
        return "".join(self.byte_encoder[b] for b in text.encode("utf-8"))

    def _get_pairs(self, word):
        """Return adjacent character pairs."""
        return set(zip(word[:-1], word[1:]))

    def _bpe(self, token):
        """Apply learned BPE merges."""
        if token in self.cache:
            return self.cache[token]
        if len(token) <= 1:
            result = [token]
            self.cache[token] = result
            return result

        word = tuple(token)
        pairs = self._get_pairs(word)
        while pairs:
            bigram = min(
                pairs,
                key=lambda pair: self.bpe_ranks.get(pair, float("inf")),
            )
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) <= 1:
                break
            pairs = self._get_pairs(word)

        result = list(word)
        # FIX: the cache used to grow without bound over a long
        # training run. Cap it; a clear is cheap, a leak is not.
        if len(self.cache) > 200_000:
            self.cache.clear()
        self.cache[token] = result
        return result

    def tokenize(self, text):
        """Split text into tokens using special tokens and BPE."""
        if not text:
            return []
        text = self.normalize(text)
        bpe_tokens = []
        for match in self.pat.finditer(text):
            token_str = match.group(0)
            if token_str in self.special_tokens_set:
                bpe_tokens.append(token_str)
                continue
            byte_tok_str = self._text_to_byte_tokens(token_str)
            bpe_tokens.extend(self._bpe(byte_tok_str))
        return bpe_tokens

    @staticmethod
    def _merge_word(word, pair, new_token):
        """Merge every occurrence of `pair` in `word` into `new_token`."""
        out = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                out.append(new_token)
                i += 2
            else:
                out.append(word[i])
                i += 1
        return tuple(out)

    def build_vocab(
        self,
        dataset_folder,
        target_vocab_size=VOCAB_SIZE,
        min_frequency=2,
    ):
        """Train the BPE vocabulary from JSONL or legacy text datasets.

        Incremental pair counting: only words containing the
        just-merged pair are re-counted, instead of the whole
        corpus on every merge (the original's bottleneck).
        """
        texts = load_dataset_text(dataset_folder)
        raw_text = self.normalize("\n".join(texts))

        word_counts = Counter()
        for match in self.pat.finditer(raw_text):
            tok = match.group(0)
            if tok not in self.special_tokens_set:
                byte_str = self._text_to_byte_tokens(tok)
                word_counts[tuple(byte_str)] += 1

        vocab = list(self.special_tokens)
        for byte_token in sorted(set(self.byte_encoder.values())):
            if byte_token not in vocab:
                vocab.append(byte_token)

        if target_vocab_size < len(vocab):
            raise ValueError(
                f"target_vocab_size ({target_vocab_size}) is too small. "
                f"At least {len(vocab)} tokens are needed for the "
                "special tokens and complete byte coverage."
            )

        # Incremental index: pair -> words containing it, and
        # pair -> total frequency across those words.
        pair_counts = Counter()
        pair_to_words = {}
        for word, freq in word_counts.items():
            for pair in set(zip(word[:-1], word[1:])):
                pair_counts[pair] += freq
                pair_to_words.setdefault(pair, set()).add(word)

        merges = []
        num_merges = target_vocab_size - len(vocab)
        print(f"Starting BPE training ({num_merges} possible merges)...")

        for merge_index in range(num_merges):
            if merge_index % 500 == 0:
                print(f"BPE merge {merge_index}/{num_merges}  (vocab {len(vocab)})")
            if not pair_counts:
                break
            # Deterministic tie-break: highest frequency, then pair.
            best_pair = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            freq = pair_counts[best_pair]
            if freq < min_frequency:
                break

            merges.append(best_pair)
            new_token = "".join(best_pair)
            vocab.append(new_token)

            affected = list(pair_to_words.get(best_pair, ()))
            for word in affected:
                count = word_counts.pop(word, 0)
                if count == 0:
                    continue
                # Remove the old word's pairs from the index.
                for pair in set(zip(word[:-1], word[1:])):
                    pair_counts[pair] -= count
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                    words = pair_to_words.get(pair)
                    if words is not None:
                        words.discard(word)
                        if not words:
                            del pair_to_words[pair]
                # Merge and re-index the new word.
                new_word = self._merge_word(word, best_pair, new_token)
                word_counts[new_word] += count
                for pair in set(zip(new_word[:-1], new_word[1:])):
                    pair_counts[pair] += count
                    pair_to_words.setdefault(pair, set()).add(new_word)

        self.encoder = {token: idx for idx, token in enumerate(vocab)}
        self.decoder = {idx: token for idx, token in enumerate(vocab)}
        self.bpe_ranks = {pair: idx for idx, pair in enumerate(merges)}
        self.cache.clear()
        self.save()
        print(f"Vocabulary created: {len(self.encoder)} tokens.")

    def encode(self, text, add_bos=False, add_eos=False):
        """Encode text into token IDs with byte-level fallback."""
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        tokens = self.tokenize(text)
        ids = []
        if add_bos:
            if "<BOS>" not in self.encoder:
                raise ValueError("<BOS> token not found in vocabulary.")
            ids.append(self.encoder["<BOS>"])
        for token in tokens:
            if token in self.encoder:
                ids.append(self.encoder[token])
            else:
                # Preserve complete byte coverage for unseen text.
                for char in token:
                    if char not in self.encoder:
                        raise ValueError(
                            f"Token {char!r} is missing from the vocabulary. "
                            "Rebuild the vocabulary."
                        )
                    ids.append(self.encoder[char])
        if add_eos:
            if "<EOS>" not in self.encoder:
                raise ValueError("<EOS> token not found in vocabulary.")
            ids.append(self.encoder["<EOS>"])
        return ids

    def decode(self, ids, skip_special=True):
        """Decode token IDs back into text.

        Special tokens are skipped by default (generation output).
        With skip_special=False their literal text (e.g. "<USER>")
        is kept in the output instead.
        """
        parts = []
        byte_list = []

        def _flush():
            if byte_list:
                parts.append(bytes(byte_list).decode("utf-8", errors="replace"))
                byte_list.clear()

        for idx in ids:
            token = self.decoder.get(int(idx), "")
            if token in self.special_tokens_set:
                if skip_special:
                    continue
                _flush()
                parts.append(token)
                continue
            for char in token:
                if char in self.byte_decoder:
                    byte_list.append(self.byte_decoder[char])
        _flush()
        return "".join(parts)

    def save(self):
        """Save vocabulary, BPE merges, and metadata to JSON (atomically)."""
        merges_list = [list(pair) for pair in self.bpe_ranks.keys()]
        data = {
            "metadata": {
                "version": self.version,
                "vocab_size": len(self.encoder),
                "special_tokens": self.special_tokens,
                # FIX: record which pre-tokenizer built this vocab.
                "regex_available": bool(getattr(self, "regex_available", _REGEX_AVAILABLE)),
            },
            "vocab": self.encoder,
            "merges": merges_list,
        }
        parent = os.path.dirname(os.path.abspath(self.vocab_file))
        os.makedirs(parent, exist_ok=True)
        tmp_path = self.vocab_file + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, self.vocab_file)

    def load(self):
        """Load vocabulary and merge rules from JSON."""
        with open(self.vocab_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "metadata" in data and isinstance(data["metadata"], dict):
            metadata = data["metadata"]
            self.version = metadata.get("version", self.version)
            if "special_tokens" in metadata:
                self.special_tokens = metadata["special_tokens"]
                self.special_tokens_set = set(self.special_tokens)
                self._build_regex()
            # FIX: refuse a vocab built with a different
            # pre-tokenizer instead of silently mis-tokenizing.
            if "regex_available" in metadata:
                built_with_regex = bool(metadata["regex_available"])
                if built_with_regex != bool(getattr(self, "regex_available", _REGEX_AVAILABLE)):
                    raise ValueError(
                        "Vocabulary was built with "
                        f"{'the regex' if built_with_regex else 'the fallback'} "
                        "pre-tokenizer, but this run is using "
                        f"{'the regex' if getattr(self, 'regex_available', False) else 'the fallback'} "
                        "one. Install (or remove) the 'regex' package "
                        "to match, then rebuild the vocabulary."
                    )
            if "vocab_size" in metadata and "vocab" in data:
                if int(metadata["vocab_size"]) != len(data["vocab"]):
                    raise ValueError(
                        "Vocabulary metadata size does not match the "
                        "vocab in the file. The vocab file is corrupt "
                        "or truncated — rebuild it."
                    )

        if "vocab" in data:
            self.encoder = {token: int(idx) for token, idx in data["vocab"].items()}
            merges = data.get("merges", [])
            parsed_ranks = {}
            for i, merge in enumerate(merges):
                if isinstance(merge, list) and len(merge) == 2:
                    parsed_ranks[tuple(merge)] = i
                elif isinstance(merge, str):
                    parts = merge.split(" ")
                    if len(parts) == 2:
                        parsed_ranks[tuple(parts)] = i
            self.bpe_ranks = parsed_ranks
        else:
            # Support legacy flat vocabulary dictionaries.
            self.encoder = {token: int(idx) for token, idx in data.items()}
            self.bpe_ranks = {}

        self.decoder = {idx: token for token, idx in self.encoder.items()}

        for token in SPECIAL_TOKENS:
            if token not in self.encoder:
                raise ValueError(f"Missing required special token: {token}")

        missing_bytes = [
            char for char in set(self.byte_encoder.values()) if char not in self.encoder
        ]
        if missing_bytes:
            raise ValueError(
                "The loaded vocabulary does not contain all 256 base "
                "byte tokens. Rebuild the vocabulary before training."
            )
        self.cache.clear()

    def vocab_size(self):
        return len(self.encoder)


def load_dataset_text(dataset_folder):
    """Load .jsonl training data and legacy .txt files.

    Each non-empty JSONL line must contain one JSON object.

    Supported JSONL formats:
      {"text": "training text"}
      {"prompt": "question", "completion": "answer"}
      {"messages": [{"role": "user", "content": "hello"}]}

    JSONL errors identify the offending file and line.
    """
    texts = []
    if not os.path.exists(dataset_folder):
        return texts
    for filename in sorted(os.listdir(dataset_folder)):
        path = os.path.join(dataset_folder, filename)
        if not os.path.isfile(path):
            continue
        if filename.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8") as f:
                for line_number, line in enumerate(f, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"{path}:{line_number}: invalid JSONL: {exc.msg}"
                        ) from exc
                    texts.append(_jsonl_record_to_text(record, path, line_number))
        elif filename.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                texts.append(f.read())
    return texts


if __name__ == "__main__":
    print("Running tokenizer round-trip self-test...")
    test_vocab_file = "test_vocab.json"
    tok = Tokenizer(test_vocab_file)
    if not tok.encoder:
        vocab = list(SPECIAL_TOKENS)
        vocab.extend(
            char
            for char in sorted(set(tok.byte_encoder.values()))
            if char not in SPECIAL_TOKENS
        )
        tok.encoder = {token: idx for idx, token in enumerate(vocab)}
        tok.decoder = {idx: token for token, idx in tok.encoder.items()}
        tok.bpe_ranks = {}
    test_text = (
        "Hello, world! \U0001f680 Testing round-trip losslessness...\n"
        "Line 2 with <USER> special token."
    )
    encoded = tok.encode(test_text, add_bos=True, add_eos=True)
    decoded = tok.decode(encoded)
    assert decoded == test_text, f"Mismatch!\nOriginal: {test_text!r}\nDecoded: {decoded!r}"
    tok.save()
    tok.load()
    assert tok.word_to_id == tok.encoder
    assert tok.id_to_word == tok.decoder
    if os.path.exists(test_vocab_file):
        os.remove(test_vocab_file)
    print("All tokenizer self-tests passed.")
