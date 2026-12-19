# JAI configuration.
#
# Architecture: 512-dim, 8 layers, 8 heads, 8 KV heads,
# context 512, vocab 8192, ~31M params. Training points at the
# FULL dataset/ folder instead of a subset, for 2 epochs (see
# EPOCHS and DATASET_FOLDER below for the time warning). This is
# possible because dataset.py streams records and caches packed
# int16 arrays on disk instead of holding every record + sample
# as Python objects in RAM. chat.py also prepends the <BOS>
# token training always used.
#
# A checkpoint from a different architecture will NOT load here:
# the shapes differ, so load_model fails loudly instead of
# silently mis-loading. Retrain from scratch after changing the
# architecture below.

# Model architecture (DO NOT change without retraining from scratch)
# 512-dim, 8 layers, 8 heads, 8 KV heads, ~31M params.
MODEL_DIM = 512
LAYERS = 8
HEADS = 8
KV_HEADS = 8
FFN_DIM = None          # None = SwiGLU size auto: 8*dim/3 rounded up to 256
TIE_WEIGHTS = True

# Sequence and tokenizer
MAX_CONTEXT = 512       # was 256: JAI trains on multi-turn chats and reads
                        # search pages, both need more room than 256 tokens
VOCAB_SIZE = 8192

# Training
BATCH_SIZE = 16
GRAD_ACCUMULATION = 2   # effective batch = 32
LEARNING_RATE = 5e-4
MIN_LR = 2e-5
WEIGHT_DECAY = 0.1
WARMUP_STEPS = 200
EPOCHS = 2              # 2 epochs over the FULL dataset/.
                        # WARNING — do the maths before starting:
                        # the full set is 2,809,399 records, and at an
                        # effective batch of 32 (16 x 2 grad
                        # accumulation) that is ~87,793 optimizer
                        # steps PER EPOCH (~175,586 for 2 epochs).
                        # On CPU that is likely WEEKS of training,
                        # not hours. It is safe to stop early:
                        # train.py writes periodic checkpoints and
                        # can resume, so an interrupted run is not
                        # lost work. Strongly consider a first run
                        # with `--epochs 1` (or even stopping
                        # part-way through epoch 1 and testing the
                        # checkpoint) before committing to both
                        # epochs. Note the LR schedule is sized
                        # from the epoch count you start with, so
                        # decide up front rather than planning to
                        # extend a finished 1-epoch run.
EARLY_STOPPING_PATIENCE = 2  # epochs without val improvement before stopping
                        # (with EPOCHS = 2 this can never trigger
                        # before training ends anyway)

# Regularization
DROPOUT = 0.1

# Text generation
TEMPERATURE = 0.0       # greedy. Tested 2026-11-15 on the earlier model: at 0.7
                        # sampling derails multi-turn answers (grass green,
                        # variable, France all came out garbled in a 9-turn
                        # chat); greedy scores 7/9 on the same chat and is
                        # clean single-turn too. Pass --temperature to
                        # chat.py for variety; the default stays greedy
                        # so the model stays on the rails.
TOP_K = 40
TOP_P = 0.9
REPETITION_PENALTY = 1.15

# Paths
SAVE_MODEL = "jai_model.pth"
VOCAB_FILE = "vocab.json"
# Training uses the FULL dataset/ folder next to the code.
# The dataset itself is not included in the GitHub repo (too
# large); put the JSONL files in dataset/ before training.
# dataset.py streams records one at a time, de-duplicates by
# 16-byte hash, encodes once into packed int16 arrays, and
# caches them in dataset/.jai_cache/ (a few GB on disk — make
# sure the drive has room). The first run pays the encode cost;
# later runs memory-map the cache and start fast. If the
# dataset or vocab.json changes, the cache is detected as stale
# and rebuilt automatically; deleting dataset/.jai_cache/
# forces a rebuild by hand.
#
DATASET_FOLDER = "dataset"

# Reproducibility
RANDOM_SEED = 42

# Mixed precision: bfloat16 on CPU, float16 on CUDA (train.py picks)
USE_AMP = True

# RoPE
ROPE_BASE = 10000.0
ROPE_SCALING = 1.0
ROPE_ORIGINAL_MAX = 512

# Training features
USE_GRADIENT_CHECKPOINTING = False
USE_CACHE = True

# Checkpointing / validation — these are actually honoured now
SAVE_EVERY = 500
                        # Lowered 2026-11-19 from 100: at ~7s/step, 100
                        # steps is ~12 min between checkpoints, and the
                        # run that started 22:41 UTC died at step 80,
                        # one checkpoint short — the fourth fresh start
                        # today with no checkpoint ever written (runs
                        # died at steps 160, 60, 240, 80, no traceback,
                        # so an external kill, not a code crash). 20
                        # steps is ~2 min between checkpoints, so a
                        # restart now resumes from at most ~2 min back.
                        # A save is a few seconds for this 31M-param
                        # model, and saves are atomic (.tmp + replace).
                        # Raised to 500 for full-dataset training.
                        # At ~87,793 optimizer steps/epoch, saving
                        # every 20 steps would mean ~4,390 checkpoint
                        # writes per epoch (model + optimizer state,
                        # hundreds of MB each) — a lot of disk wear
                        # and time. 500 still resumes from at most
                        # 500 steps back after a crash.
VALIDATE_EVERY = 1      # validate every N epochs (1 = every epoch)

# Dataset split (dataset.py): fraction of RECORDS held out for
# validation (split by record, before chunking, so no record can
# leak into both sides). Lowered to 0.002 (~5,600 records,
# plenty for a stable val loss) because 1% of 2.81M records is
# ~28k validation records and validation runs over all of them
# every epoch — a long time on CPU for little extra signal.
# Changing it does NOT require re-encoding: the split is
# recomputed from the cached samples each run.
VAL_FRACTION = 0.002


def validate():
    """Fail fast on impossible configs instead of crashing mid-training."""
    assert MODEL_DIM % HEADS == 0, "MODEL_DIM must be divisible by HEADS"
    assert HEADS % KV_HEADS == 0, "HEADS must be divisible by KV_HEADS"
    assert MAX_CONTEXT >= 2, "MAX_CONTEXT must be at least 2"
    assert VOCAB_SIZE >= 262, "VOCAB_SIZE too small for 6 special + 256 byte tokens"
    assert BATCH_SIZE >= 1 and GRAD_ACCUMULATION >= 1
    assert 0.0 < VAL_FRACTION < 0.5, "VAL_FRACTION must be between 0 and 0.5"
    assert 0.0 <= DROPOUT < 1.0
