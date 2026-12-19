"""JAI dataset — memory-efficient streaming + packed on-disk cache.

Public interface (unchanged from earlier):
    JAIDataset(split)                  split is "train" or "val"
    collate_batch(batch, pad_id)       -> (x, y) LongTensors
    load_records(folder)               -> (records, n_files, duplicates)
    encode_record_with_mask(tok, rec)  -> (input_ids, labels)

Training semantics (unchanged from earlier, deliberately):
  * Records are de-duplicated by exact normalised JSON BEFORE the
    train/val split, first occurrence wins, files read in sorted
    name order — so no example can leak across the split.
  * Only assistant tokens (plus the assistant newline and the
    final <EOS>) contribute to the loss; prompt tokens are -100.
    Plain {"text": ...} records train on every token except <BOS>.
  * Chunking is the earlier logic exactly: chunk_length =
    MAX_CONTEXT + 1, stride = MAX_CONTEXT // 2, x = chunk[:-1],
    y = labels[1:], all-masked chunks skipped.
  * The split is by RECORD (not by chunk/sample): record indices
    are shuffled with random.Random(RANDOM_SEED), n_val uses the
    earlier formula, val takes the first n_val records and train the
    rest. Samples are then shuffled with
    random.Random(RANDOM_SEED + 0 for train / + 1 for val), the
    same permutation applied earlier to its sample list.
  * __getitem__ returns (list[int], list[int]), so collate_batch
    and train.py / finetune.py need no changes.

What changed (the earlier loader could not train on the full dataset):
  earlier load_records() held every record as a Python dict, then
  JAIDataset encoded the selected split into a list of
  (list, list) samples — and train.py built it TWICE (train and
  val), re-reading and re-encoding everything. On ~7M records
  that is many GB of Python objects and it OOM'd (which is why
  earlier trained on the dataset subset).

  the current loader streams instead:
    1. Records are read one at a time, file by file, and each
       record is discarded right after encoding. De-duplication
       keeps only a set of 16-byte hash digests (128-bit; a
       collision between two different records is negligible),
       never the records themselves.
    2. Every unique record (train AND val together) is encoded
       ONCE into packed numpy arrays: input_ids int16, labels
       int16, offsets int64 (sample i is
       input_ids[offsets[i]:offsets[i+1]]), record_index int32
       (which record each sample came from). Vocab 8192 and the
       -100 mask both fit int16; this is asserted, not assumed.
    3. The arrays are cached as .npy files + meta.json in
       <dataset_folder>/.jai_cache/. The cache key in meta.json
       covers the dataset folder's absolute path, every data
       file's name/size/mtime_ns, the vocab file's
       path/size/mtime_ns, and MAX_CONTEXT (chunking depends on
       it). RANDOM_SEED / VAL_FRACTION are deliberately NOT in
       the key: the encoded samples do not depend on them, the
       split is recomputed from record_index on every run, so
       changing the seed or val fraction never forces a
       re-encode. A stale/corrupt cache is rebuilt automatically;
       deleting .jai_cache/ forces a rebuild by hand.
    4. Later runs (including the val instantiation right after
       train in the same process) memory-map the .npy files with
       mmap_mode="r": the OS pages in only the samples actually
       read, so RAM use is the sample-order array (4 bytes per
       sample) plus whatever batches are in flight, not the
       whole dataset. The cache build itself streams to disk
       through small buffers, so peak RAM is roughly the digest
       set (~50-80 bytes per unique record) plus the tokenizer.

  numpy note: requirements.txt lists torch>=2.0 and regex.
  torch depends on numpy, so numpy is present wherever torch is
  installed; it is still worth adding an explicit `numpy` line
  to requirements.txt so this file's dependency is not implicit.

  Known limits, stated plainly:
    * A single .txt file is read whole (it is one record, as in
      earlier). JSONL — the normal format — streams line by line.
    * The cache is a few GB for a multi-million-record dataset
      (4 bytes per token for ids+labels, 12 bytes per sample for
      offsets+record_index). Make sure the drive has room.
    * Two training processes building the same cache at the same
      time can race on the directory rename; build once first.
    * If vocab.json is missing, building it (tokenizer.py
      build_vocab) still loads all dataset text into RAM, as in
      earlier. Keep the existing vocab.json; do not delete it.
"""
import hashlib
import json
import os
import random
import shutil
import struct
import sys
from array import array

try:
    import numpy as np
except ImportError as exc:  # torch normally pulls numpy in
    raise ImportError(
        "dataset.py needs numpy (packed sample cache). It is a "
        "dependency of torch, so `pip install torch` provides it; "
        "otherwise `pip install numpy`."
    ) from exc

import torch
from torch.utils.data import Dataset

from tokenizer import Tokenizer, _jsonl_record_to_text
from config import (
    DATASET_FOLDER,
    VOCAB_FILE,
    MAX_CONTEXT,
    RANDOM_SEED,
    VAL_FRACTION,
)

__all__ = ["JAIDataset", "collate_batch", "load_records",
           "encode_record_with_mask", "LengthBucketBatchSampler"]

_CACHE_DIRNAME = ".jai_cache"
_CACHE_FORMAT_VERSION = 1
# Fixed .npy header size written by _NpyStreamWriter (see below).
_NPY_HEADER_BYTES = 128
# Flush a writer buffer to disk once it holds this many values.
# 1M int16 values is a 2 MB buffer — small, and writes stay large
# enough to be efficient.
_FLUSH_VALUES = 1_000_000
# Progress line every this many unique records while encoding.
_PROGRESS_EVERY = 100_000


def _resolve_dataset_folder(folder):
    """Return the folder to train on, exactly as configured."""
    return folder


# --------------------------------------------------
# Record identity / de-duplication
# --------------------------------------------------

def _record_key(record):
    """Stable identity for de-duplication (exact JSON, sorted keys).

    Kept from earlier for load_records() compatibility.
    """
    text = json.dumps(record, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record_digest16(record):
    """16-byte digest of the exact normalised JSON.

    Same normalised form as _record_key, truncated to 128 bits
    so the de-duplication set for ~7M records stays a few
    hundred MB at most instead of also holding hex strings.
    """
    text = json.dumps(record, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).digest()[:16]


# --------------------------------------------------
# Streaming record reader
# --------------------------------------------------

def _dataset_files(dataset_folder):
    """Sorted [(filename, path)] of data files (.jsonl / .txt).

    Sorted order matters: it fixes record order, which fixes
    which copy of a duplicate is kept and the record indices the
    seeded split shuffles. Non-data files and subdirectories
    (including .jai_cache) are ignored, as in earlier.
    """
    if not os.path.isdir(dataset_folder):
        return []
    files = []
    for filename in sorted(os.listdir(dataset_folder)):
        path = os.path.join(dataset_folder, filename)
        if not os.path.isfile(path):
            continue
        if filename.endswith(".jsonl") or filename.endswith(".txt"):
            files.append((filename, path))
    return files


def _iter_dataset_records(dataset_folder):
    """Yield (record, path, line_number) one record at a time.

    line_number is None for .txt files (one record per file).
    Nothing is accumulated: the caller must finish with each
    record before asking for the next. Invalid JSON raises
    ValueError naming path:line, as in earlier.
    """
    for filename, path in _dataset_files(dataset_folder):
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
                    yield record, path, line_number
        else:  # .txt: the whole file is one plain-text record
            with open(path, "r", encoding="utf-8") as f:
                yield {"text": f.read()}, path, None


def load_records(dataset_folder):
    """Load every JSONL record in the folder, de-duplicated.

    Returns (records, n_files, n_duplicates_removed).
    Plain .txt files are kept as {"text": ...} records.

    WARNING: this loads ALL records into RAM as Python dicts.
    It is kept for compatibility and small folders / inspection
    only. JAIDataset does NOT use it — it streams via
    _iter_dataset_records and the packed cache.
    """
    records = []
    seen = set()
    duplicates = 0
    n_files = len(_dataset_files(dataset_folder))
    for record, _path, _line in _iter_dataset_records(dataset_folder):
        key = _record_key(record)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        records.append(record)
    return records, n_files, duplicates


# --------------------------------------------------
# Encoding (exact earlier masking semantics)
# --------------------------------------------------

def encode_record_with_mask(tokenizer, record):
    """Encode one record as (input_ids, labels).

    Labels are -100 everywhere except on assistant content
    (and the trailing <EOS>), so training only learns to
    produce answers, not to predict prompts. Plain-text
    records train on all tokens.
    """
    bos = tokenizer.word_to_id["<BOS>"]
    eos = tokenizer.word_to_id["<EOS>"]
    pad = tokenizer.word_to_id["<PAD>"]  # noqa: F841 (kept from earlier)

    if isinstance(record, dict) and isinstance(record.get("messages"), list):
        ids = [bos]
        labels = [-100]
        role_tokens = {
            "system": "<SYSTEM>",
            "user": "<USER>",
            "assistant": "<ASSISTANT>",
        }
        for message in record["messages"]:
            role = message.get("role")
            content = message.get("content", "")
            if role not in role_tokens:
                raise ValueError(f"Unsupported role {role!r}.")
            prefix_ids = tokenizer.encode(f"{role_tokens[role]}\n")
            content_ids = tokenizer.encode(content)
            train_this = role == "assistant"
            ids.extend(prefix_ids)
            labels.extend([-100] * len(prefix_ids))
            ids.extend(content_ids)
            labels.extend(content_ids if train_this else [-100] * len(content_ids))
            # The newline after an ASSISTANT message must be
            # TRAINED, not masked: the model is trained to predict
            # <EOS> after that newline, but if it is never trained
            # to predict the newline itself, it never reaches the
            # <EOS> state in generation and rambles after a correct
            # answer. Newlines after system/user stay masked.
            nl_ids = tokenizer.encode("\n")
            ids.extend(nl_ids)
            labels.extend(nl_ids if train_this else [-100] * len(nl_ids))
        ids.append(eos)
        labels.append(eos)
        return ids, labels

    if isinstance(record, dict) and ("prompt" in record or "completion" in record):
        prompt_ids = tokenizer.encode(
            f"<USER>\n{record.get('prompt', '')}\n<ASSISTANT>\n"
        )
        completion_ids = tokenizer.encode(record.get("completion", ""))
        ids = [bos] + prompt_ids + completion_ids + [eos]
        labels = [-100] * (1 + len(prompt_ids)) + completion_ids + [eos]
        return ids, labels

    # Plain text: train on everything.
    text = _jsonl_record_to_text(record, "<record>", 0) if isinstance(record, dict) else str(record)
    ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    labels = list(ids)
    labels[0] = -100  # do not train on <BOS> itself
    return ids, labels


def _iter_sample_chunks(ids, labels, max_context):
    """Yield (x, y) samples for one encoded record — earlier logic exactly.

    Single chunk for the usual short example; sliding window
    (stride = max_context // 2) only for long documents.
    All-masked chunks (prompt-only slices) are skipped: they
    teach nothing.
    """
    if len(ids) < 2:
        return
    chunk_length = max_context + 1
    stride = max(1, max_context // 2)
    for start in range(0, len(ids) - 1, stride):
        chunk_ids = ids[start:start + chunk_length]
        chunk_labels = labels[start:start + chunk_length]
        if len(chunk_ids) < 2:
            continue
        x = chunk_ids[:-1]
        y = chunk_labels[1:]
        if all(t == -100 for t in y):
            if start + chunk_length >= len(ids):
                break
            continue
        yield x, y
        if start + chunk_length >= len(ids):
            break


def collate_batch(batch, pad_id):
    """Pad a batch to its longest example (not to MAX_CONTEXT).

    batch: list of (input_ids, labels) int lists.
    Returns (x, y) LongTensors, y padded with -100.
    """
    if not batch:
        raise ValueError("collate_batch got an empty batch.")
    max_len = max(len(ids) for ids, _ in batch)
    xs, ys = [], []
    for ids, labels in batch:
        pad_len = max_len - len(ids)
        xs.append(ids + [pad_id] * pad_len)
        ys.append(labels + [-100] * pad_len)
    return (
        torch.tensor(xs, dtype=torch.long),
        torch.tensor(ys, dtype=torch.long),
    )


class LengthBucketBatchSampler:
    """Batches of similar-length samples, still shuffled.

    collate_batch pads every batch to its longest sample, so a
    fully random batch pays for its longest member 16 times.
    On the full dataset (mean ~52 tokens/sample) random batches process
    ~82% extra padded positions; grouping similar lengths cuts
    that to ~1%, which is a large CPU saving over a multi-day run.

    Randomness is preserved the standard way: shuffle everything,
    sort only inside large "megabatches", form batches, then
    shuffle the batch order. Every sample appears exactly once
    per epoch, batches arrive in random order, and the order is
    fully determined by `seed`, so train.py's resume (which
    recreates the loader for the epoch and skips finished
    batches) sees exactly the same batches again.
    """

    def __init__(self, lengths, batch_size, seed=0, megabatch_size=16000):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.seed = seed
        self.megabatch_size = max(self.batch_size, int(megabatch_size))

    def __len__(self):
        return -(-len(self.lengths) // self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        batches = []
        for start in range(0, len(indices), self.megabatch_size):
            chunk = indices[start:start + self.megabatch_size]
            chunk.sort(key=lambda i: self.lengths[i])
            for b in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b:b + self.batch_size])
        rng.shuffle(batches)
        return iter(batches)


# --------------------------------------------------
# Packed cache: streaming .npy writer
# --------------------------------------------------

def _make_npy_header(descr, count):
    """A valid .npy v1.0 header of exactly _NPY_HEADER_BYTES.

    The .npy format is: magic, version, header length, then a
    Python-dict literal padded with spaces and a newline so the
    whole header is a multiple of 64 bytes. Fixing the total at
    128 bytes lets the writer stream data first and seek back to
    fill in the final shape, without knowing the count upfront
    and without holding the array in RAM.
    """
    dict_text = (f"{{'descr': '{descr}', 'fortran_order': False, "
                 f"'shape': ({count},), }}")
    header_len = _NPY_HEADER_BYTES - 10  # magic(6) + version(2) + len(2)
    if len(dict_text) + 1 > header_len:
        raise ValueError(f".npy header does not fit: {dict_text!r}")
    header = dict_text + " " * (header_len - len(dict_text) - 1) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", header_len) \
        + header.encode("latin-1")


class _NpyStreamWriter:
    """Stream values into a 1-D .npy file through a small buffer.

    descr is the numpy dtype string ('<i2', '<i4', '<i8');
    typecode is the matching array module code ('h', 'i', 'q').
    Values are buffered in an array (2-8 bytes each, not Python
    ints) and flushed to disk in ~1M-value chunks.
    """

    def __init__(self, path, descr, typecode, expected_itemsize):
        if array(typecode).itemsize != expected_itemsize:
            raise RuntimeError(
                f"array({typecode!r}) is {array(typecode).itemsize} bytes "
                f"on this platform, expected {expected_itemsize}; "
                "the packed cache writer cannot run here."
            )
        self.path = path
        self.descr = descr
        self.typecode = typecode
        self.count = 0
        self._buffer = array(typecode)
        self._file = open(path, "wb")
        # Placeholder; finalize() seeks back and writes the real
        # header once the final count is known.
        self._file.write(b"\x00" * _NPY_HEADER_BYTES)

    def extend(self, values):
        self._buffer.extend(values)
        self.count += len(values)
        if len(self._buffer) >= _FLUSH_VALUES:
            self._flush()

    def append(self, value):
        self._buffer.append(value)
        self.count += 1
        if len(self._buffer) >= _FLUSH_VALUES:
            self._flush()

    def _flush(self):
        if not self._buffer:
            return
        if sys.byteorder != "little":
            self._buffer.byteswap()
        self._buffer.tofile(self._file)
        del self._buffer[:]

    def finalize(self):
        self._flush()
        self._file.seek(0)
        self._file.write(_make_npy_header(self.descr, self.count))
        self._file.close()
        self._file = None
        return self.count

    def abort(self):
        if self._file is not None:
            try:
                self._file.close()
            finally:
                self._file = None


# --------------------------------------------------
# Packed cache: key, load, build
# --------------------------------------------------

def _cache_key(dataset_folder, vocab_file, max_context):
    """Everything the encoded samples depend on, and nothing else.

    Seed / val fraction are excluded on purpose (see module
    docstring): they only choose which cached samples are train
    vs val, recomputed on every instantiation.
    """
    files = []
    for filename, path in _dataset_files(dataset_folder):
        stat = os.stat(path)
        files.append({
            "name": filename,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        })
    if os.path.isfile(vocab_file):
        vocab_stat = os.stat(vocab_file)
        vocab_size, vocab_mtime = vocab_stat.st_size, vocab_stat.st_mtime_ns
    else:
        vocab_size, vocab_mtime = None, None
    return {
        "format_version": _CACHE_FORMAT_VERSION,
        "dataset_folder": os.path.abspath(dataset_folder),
        "files": files,
        "vocab_file": os.path.abspath(vocab_file),
        "vocab_size": vocab_size,
        "vocab_mtime_ns": vocab_mtime,
        "max_context": int(max_context),
        "chunk_length": int(max_context) + 1,
        "stride": max(1, int(max_context) // 2),
    }


def _cache_paths(cache_dir):
    return {
        "input_ids": os.path.join(cache_dir, "input_ids.npy"),
        "labels": os.path.join(cache_dir, "labels.npy"),
        "offsets": os.path.join(cache_dir, "offsets.npy"),
        "record_index": os.path.join(cache_dir, "record_index.npy"),
        "meta": os.path.join(cache_dir, "meta.json"),
    }


def _close_arrays(arrays):
    for arr in (arrays or {}).values():
        mmap_obj = getattr(arr, "_mmap", None)
        if mmap_obj is not None:
            try:
                mmap_obj.close()
            except Exception:
                pass


def _try_load_cache(cache_dir, key):
    """Return (meta, arrays, None) on a valid cache hit.

    On any miss/corruption return (None, None, reason). Arrays
    are memory-mapped read-only; the caller owns them.
    """
    paths = _cache_paths(cache_dir)
    if not os.path.isdir(cache_dir):
        return None, None, "no cache yet"
    try:
        with open(paths["meta"], "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return None, None, "cache meta.json missing or unreadable"
    if meta.get("key") != key:
        return None, None, ("dataset files, vocab file, or "
                            "MAX_CONTEXT changed since the cache "
                            "was built")
    arrays = {}
    try:
        n_samples = int(meta["n_samples"])
        total_tokens = int(meta["total_tokens"])
        expected = {
            "input_ids": (np.int16, (total_tokens,)),
            "labels": (np.int16, (total_tokens,)),
            "offsets": (np.int64, (n_samples + 1,)),
            "record_index": (np.int32, (n_samples,)),
        }
        for name, (dtype, shape) in expected.items():
            arr = np.load(paths[name], mmap_mode="r")
            if arr.dtype != np.dtype(dtype) or arr.shape != shape:
                raise ValueError(
                    f"{name}.npy has dtype {arr.dtype} shape "
                    f"{arr.shape}, expected {np.dtype(dtype)} {shape}")
            arrays[name] = arr
        # Touch first/last values so a truncated file fails here,
        # not mid-training. offsets must span exactly the tokens.
        if int(arrays["offsets"][0]) != 0 \
                or int(arrays["offsets"][-1]) != total_tokens:
            raise ValueError("offsets.npy does not span total_tokens")
        if total_tokens:
            int(arrays["input_ids"][-1])
            int(arrays["labels"][-1])
        if n_samples:
            int(arrays["record_index"][-1])
    except Exception as exc:
        _close_arrays(arrays)
        return None, None, f"cache is corrupt ({exc})"
    return meta, arrays, None


def _build_cache(dataset_folder, tokenizer, max_context, key):
    """Stream-encode every unique record into the packed cache.

    Writes to a temp directory inside the dataset folder (same
    filesystem, so the final rename is atomic-ish), then swaps
    it into place. A failed build (bad JSON, unsupported role,
    disk full) leaves any previous cache untouched and removes
    the temp directory. Returns (meta, arrays) memory-mapped
    from the finished cache.
    """
    # int16 storage is only safe if every token id fits. Vocab
    # 8192 fits easily; assert rather than silently overflow if
    # someone rebuilds a huge vocab. -100 also fits int16.
    max_token_id = max(tokenizer.word_to_id.values())
    min_token_id = min(tokenizer.word_to_id.values())
    assert 0 <= min_token_id and max_token_id < 32767, (
        f"token ids {min_token_id}..{max_token_id} do not fit the "
        "int16 packed cache (need 0 <= id < 32767)")

    cache_dir = os.path.join(dataset_folder, _CACHE_DIRNAME)
    tmp_dir = os.path.join(
        dataset_folder, f"{_CACHE_DIRNAME}.tmp-{os.getpid()}")
    old_dir = os.path.join(
        dataset_folder, f"{_CACHE_DIRNAME}.old-{os.getpid()}")
    for stale in (tmp_dir, old_dir):
        if os.path.isdir(stale):
            shutil.rmtree(stale, ignore_errors=True)
    os.makedirs(tmp_dir)
    paths = _cache_paths(tmp_dir)

    writers = {}
    seen = set()
    n_records = 0
    duplicates = 0
    n_samples = 0
    total_tokens = 0
    last_path = None
    try:
        writers["input_ids"] = _NpyStreamWriter(
            paths["input_ids"], "<i2", "h", 2)
        writers["labels"] = _NpyStreamWriter(
            paths["labels"], "<i2", "h", 2)
        writers["offsets"] = _NpyStreamWriter(
            paths["offsets"], "<i8", "q", 8)
        writers["record_index"] = _NpyStreamWriter(
            paths["record_index"], "<i4", "i", 4)
        writers["offsets"].append(0)

        for record, path, line_number in _iter_dataset_records(dataset_folder):
            if path != last_path:
                last_path = path
                print(f"  reading {os.path.basename(path)} ...")
            digest = _record_digest16(record)
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            record_index = n_records
            n_records += 1
            if record_index >= 2 ** 31:
                raise ValueError("too many records for int32 record_index")
            try:
                ids, labels = encode_record_with_mask(tokenizer, record)
            except ValueError as exc:
                # Name the exact source line: with millions of
                # records, "Unsupported role 'tool'." alone is
                # not findable.
                where = f"{path}:{line_number}" if line_number else path
                raise ValueError(f"{where}: {exc}") from exc
            # The record dict and its encoding are discarded after
            # this loop iteration; only packed samples survive.
            del record
            for x, y in _iter_sample_chunks(ids, labels, max_context):
                writers["input_ids"].extend(x)
                writers["labels"].extend(y)
                total_tokens += len(x)
                writers["offsets"].append(total_tokens)
                writers["record_index"].append(record_index)
                n_samples += 1
            if n_records % _PROGRESS_EVERY == 0:
                print(f"  encoded {n_records:,} unique records, "
                      f"{n_samples:,} samples, {total_tokens:,} tokens, "
                      f"{duplicates:,} duplicates skipped ...")

        if n_records < 2:
            raise ValueError(
                "At least two documents are required. "
                "Check the dataset folder and file formats.")
        if n_samples == 0:
            raise ValueError(
                "No usable samples could be encoded from "
                f"{dataset_folder} (every record was empty or "
                "fully masked).")

        for writer in writers.values():
            writer.finalize()
        writers = {}

        meta = {
            "key": key,
            "n_records": n_records,
            "n_files": len(key["files"]),
            "duplicates_removed": duplicates,
            "n_samples": n_samples,
            "total_tokens": total_tokens,
            "dtypes": {
                "input_ids": "int16",
                "labels": "int16",
                "offsets": "int64",
                "record_index": "int32",
            },
            "note": ("Split (seed/val fraction) is not part of the "
                     "cache key; it is recomputed from record_index "
                     "on every run."),
        }
        with open(paths["meta"], "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, sort_keys=True)
            f.write("\n")
    except BaseException:
        for writer in writers.values():
            writer.abort()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    finally:
        # Free the digest set before the caller allocates its
        # sample-order arrays.
        seen.clear()

    # Swap the finished cache into place. Renaming directories
    # on the same filesystem is atomic; the brief window with no
    # .jai_cache (between the two renames) only matters if
    # another process starts training at that exact moment.
    if os.path.isdir(cache_dir):
        os.rename(cache_dir, old_dir)
        try:
            os.rename(tmp_dir, cache_dir)
        except BaseException:
            os.rename(old_dir, cache_dir)
            raise
        # On Windows this can fail if another process still has
        # the old cache memory-mapped; leaving the old directory
        # behind is harmless (delete it by hand later).
        shutil.rmtree(old_dir, ignore_errors=True)
    else:
        os.rename(tmp_dir, cache_dir)

    cache_bytes = sum(
        os.path.getsize(p) for p in _cache_paths(cache_dir).values()
        if os.path.isfile(p))
    print(f"Cache built: {n_records:,} unique records from "
          f"{len(key['files'])} files ({duplicates:,} duplicates "
          f"removed), {n_samples:,} samples, {total_tokens:,} tokens, "
          f"{cache_bytes / 1e6:.1f} MB in {cache_dir}")

    meta, arrays, reason = _try_load_cache(cache_dir, key)
    if meta is None:
        raise RuntimeError(
            f"cache was built but could not be reloaded: {reason}")
    return meta, arrays


# --------------------------------------------------
# Dataset
# --------------------------------------------------

class _SampleView:
    """Lazy sequence view over a JAIDataset's samples.

    Exists for earlier compatibility: train.py does
    `train_dataset.samples = train_dataset.samples[:N]` for
    --max-examples. Slicing this view materialises only the
    sliced samples as a list of tuples; len()/indexing/iterating
    the view itself materialises nothing.
    """

    def __init__(self, dataset):
        self._dataset = dataset

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, index):
        return self._dataset[index]

    def __iter__(self):
        for i in range(len(self._dataset)):
            yield self._dataset[i]


class JAIDataset(Dataset):
    """Train/val split over the packed, memory-mapped sample cache.

    Reads DATASET_FOLDER / VOCAB_FILE / MAX_CONTEXT /
    RANDOM_SEED / VAL_FRACTION from this module's globals at
    construction time, so finetune.py's
    `dataset_module.DATASET_FOLDER = args.dataset` still works.
    """

    def __init__(self, split="train"):
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        self.split = split
        self._samples_override = None
        print(f"Initializing {split} dataset...")

        dataset_folder = _resolve_dataset_folder(DATASET_FOLDER)
        vocab_file = VOCAB_FILE
        max_context = MAX_CONTEXT
        if not os.path.isdir(dataset_folder):
            raise ValueError(
                f"Dataset folder not found: {dataset_folder}. "
                "Put the JSONL dataset in a dataset/ folder next "
                "to the code (dataset is not included in the repo), "
                "or check DATASET_FOLDER in config.py.")
        if max_context < 2:
            raise ValueError("MAX_CONTEXT must be at least 2.")

        self.tokenizer = Tokenizer(vocab_file)
        if not self.tokenizer.word_to_id:
            # earlier behaviour, kept with a warning: build_vocab loads
            # all dataset text into RAM (tokenizer.py), which is
            # exactly what this file avoids everywhere else.
            print("WARNING: no vocabulary found; building one loads "
                  "all dataset text into RAM. Keep vocab.json to "
                  "avoid this on a large dataset.")
            self.tokenizer.build_vocab(dataset_folder)
        self.pad_id = self.tokenizer.word_to_id["<PAD>"]

        key = _cache_key(dataset_folder, vocab_file, max_context)
        cache_dir = os.path.join(dataset_folder, _CACHE_DIRNAME)
        meta, arrays, reason = _try_load_cache(cache_dir, key)
        if meta is not None:
            print(f"Reusing packed cache in {cache_dir} "
                  f"({meta['n_records']:,} records, "
                  f"{meta['n_samples']:,} samples, "
                  f"{meta['total_tokens']:,} tokens; memory-mapped, "
                  "no re-encoding).")
        else:
            print(f"Building packed cache in {cache_dir} ({reason}). "
                  "This streams and encodes the whole dataset once; "
                  "later runs reuse it.")
            meta, arrays = _build_cache(
                dataset_folder, self.tokenizer, max_context, key)

        self.cache_dir = cache_dir
        self.meta = meta
        self.n_records = int(meta["n_records"])
        self._input_ids = arrays["input_ids"]
        self._labels = arrays["labels"]
        self._offsets = arrays["offsets"]
        self._record_index = arrays["record_index"]

        # --- Split by record: exact earlier semantics. ---
        # random.shuffle on a numpy array makes the same RNG calls
        # in the same order as shuffling a Python list, so this is
        # the identical permutation earlier produced, without a list of
        # millions of Python ints.
        indices = np.arange(self.n_records, dtype=np.int64)
        random.Random(RANDOM_SEED).shuffle(indices)
        n_val = max(100, min(len(indices) - 1,
                             int(len(indices) * VAL_FRACTION)))
        # Keep at least 100 training examples even on tiny datasets.
        n_val = min(n_val, max(1, len(indices) - 100)) \
            if len(indices) > 200 else max(1, len(indices) // 10)
        if split == "train":
            selected = np.array(indices[n_val:], dtype=np.int64)
        else:
            selected = np.array(indices[:n_val], dtype=np.int64)
        del indices
        self.record_indices = selected

        # --- Sample order for the selected records. ---
        # Samples are stored grouped by record (streaming order),
        # so each record's samples are one contiguous range.
        # Rebuild earlier's pre-shuffle order — selected records in
        # shuffled-record order, chunks in order — vectorised:
        # position p in the order belongs to some selected record,
        # at (its first sample + offset within the record).
        counts = np.bincount(self._record_index,
                             minlength=self.n_records)
        starts = np.cumsum(counts, dtype=np.int64)
        starts -= counts  # first sample index of each record
        selected_counts = counts[selected]
        n_selected_samples = int(selected_counts.sum())
        if n_selected_samples == 0:
            raise ValueError(f"No usable samples created for {split}.")
        dest_starts = np.cumsum(selected_counts, dtype=np.int64)
        dest_starts -= selected_counts
        order = np.arange(n_selected_samples, dtype=np.int64)
        order -= np.repeat(dest_starts, selected_counts)
        order += np.repeat(starts[selected], selected_counts)
        del counts, starts, selected_counts, dest_starts

        # Tokens in this split, for the summary line (earlier printed
        # the same number). Computed before the shuffle, while
        # order is still grouped by record.
        selected_tokens = int(
            (self._offsets[order + 1] - self._offsets[order]).sum())

        # Same sample shuffle earlier applied to its sample list.
        random.Random(RANDOM_SEED + (0 if split == "train" else 1)
                      ).shuffle(order)
        # 4 bytes/sample in RAM when it fits (it will for any
        # realistic dataset); int64 only past 2B samples.
        if int(meta["n_samples"]) < 2 ** 31:
            order = order.astype(np.int32)
        self._order = order

        print(
            f"Created {len(self)} samples for {split} "
            f"({selected_tokens:,} tokens, avg "
            f"{selected_tokens // max(1, len(self))} tok/sample, "
            f"from {len(selected):,} of {self.n_records:,} records)."
        )

    # -- earlier compatibility: .samples view / truncation assignment --
    @property
    def samples(self):
        """Lazy view of (input_ids, labels) samples. See _SampleView."""
        if self._samples_override is not None:
            return self._samples_override
        return _SampleView(self)

    @samples.setter
    def samples(self, value):
        # train.py --max-examples assigns a truncated list of
        # tuples. Store it as an override; __len__/__getitem__
        # then serve from it. Assigning a huge list materialises
        # it — that is the caller's choice, as in earlier. Assign
        # None to clear the override and return to the cache.
        self._samples_override = None if value is None else list(value)

    def __len__(self):
        if self._samples_override is not None:
            return len(self._samples_override)
        return len(self._order)

    def __getitem__(self, index):
        if self._samples_override is not None:
            return self._samples_override[index]
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(
                f"sample index {index} out of range for {len(self)} samples")
        sample_index = int(self._order[index])
        start = int(self._offsets[sample_index])
        end = int(self._offsets[sample_index + 1])
        return (self._input_ids[start:end].tolist(),
                self._labels[start:end].tolist())

    def sample_lengths(self):
        """Token length of every sample, in __getitem__ order.

        Used by LengthBucketBatchSampler so similar-length
        samples share a batch and padding waste stays near zero.
        """
        if self._samples_override is not None:
            return [len(ids) for ids, _ in self._samples_override]
        order = self._order.astype(np.int64)
        return (self._offsets[order + 1]
                - self._offsets[order]).astype(np.int64).tolist()

    def sample_record_index(self, index):
        """Which source record sample `index` came from.

        Lets callers/tests verify train/val are disjoint by
        record without touching private arrays.
        """
        if index < 0:
            index += len(self)
        return int(self._record_index[int(self._order[index])])

    def close(self):
        """Release the memory-mapped cache files.

        Optional on Linux; on Windows it matters before deleting
        or rebuilding the cache directory by hand.
        """
        _close_arrays({
            "input_ids": self._input_ids,
            "labels": self._labels,
            "offsets": self._offsets,
            "record_index": self._record_index,
        })
