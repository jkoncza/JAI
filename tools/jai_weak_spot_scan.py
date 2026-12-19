#!/usr/bin/env python3
"""Scan raw JAI for weak spots and build a visual report.

Copy this file into your JAI folder, then run:
    python jai_weak_spot_scan.py

Defaults assume the model file is named jai_model.pth (as in the delivered
JAI zip). It writes:
    jai-weak-spots.json
    jai-weak-spots.html

This tests the RAW model only: greedy generation, no calculator, no search,
no repetition penalty, and no other chat helpers. That is deliberate — the
point is to see what the model itself knows and where it garbles.

Generation uses JAI's KV cache: prefill the prompt once, then feed one new
token at a time.
"""
import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict

# Each test: category, question, expected keyword groups.
# A group passes if ANY alternative in it appears in the answer.
# The test passes if every group passes; partial if at least half pass
# (or a partial keyword appears); otherwise fail. Keyword scoring is a
# first pass only — always read the actual answers too.
TESTS = [
    # Geography / facts
    dict(category="Geography & facts", question="What is the capital of France?",
         groups=[["paris"]]),
    dict(category="Geography & facts", question="What is the capital of Japan?",
         groups=[["tokyo"]]),
    dict(category="Geography & facts", question="Who is the governor of Ohio?",
         groups=[["dewine", "de wine"]], partial=["ohio", "governor"],
         note="Current-office fact; answer can go stale after an election/term change."),

    # Science definitions
    dict(category="Science definitions", question="What is photosynthesis?",
         groups=[["plant", "plants"], ["sunlight", "light", "sun"],
                 ["oxygen", "glucose", "sugar", "energy", "food"]]),
    dict(category="Science definitions", question="Why is the sky blue?",
         groups=[["scatter", "scattering", "rayleigh"], ["air", "atmosphere", "sunlight", "light"]]),
    dict(category="Science definitions", question="What is gravity?",
         groups=[["force", "pull", "attract"], ["mass", "earth", "objects", "matter"]]),

    # Programming definitions
    dict(category="Programming definitions", question="What is Python?",
         groups=[["programming language", "language"], ["code", "computer", "software", "program"]],
         partial=["print", "def ", "code"]),
    dict(category="Programming definitions", question="What is a variable in programming?",
         groups=[["store", "stores", "holds", "hold", "contains"],
                 ["value", "data", "information", "number", "text"]]),
    dict(category="Programming definitions", question="What is a for loop?",
         groups=[["repeat", "repeats", "loop", "iterate", "iterates"],
                 ["each", "sequence", "list", "range", "items", "times"]]),

    # Math
    dict(category="Math", question="What is 87 + 15?", groups=[["102"]]),
    dict(category="Math", question="What is 15% of 200?", groups=[["30"]]),
    dict(category="Math", question="What is the square root of 49?", groups=[["7"]]),

    # Reasoning
    dict(category="Reasoning", question="What number comes next: 2, 4, 8, 16, ?",
         groups=[["32"]]),
    dict(category="Reasoning",
         question="All cats are mammals. Whiskers is a cat. Is Whiskers a mammal?",
         groups=[["yes"], ["mammal"]]),
    dict(category="Reasoning",
         question="Sara has 3 bags with 4 marbles in each bag. How many marbles does she have in all?",
         groups=[["12"]]),

    # Language
    dict(category="Language", question="How do you say hello in German?",
         groups=[["hallo"]]),
    dict(category="Language", question="How do you say hello in Japanese?",
         groups=[["konnichiwa"]]),
    dict(category="Language", question="How do you say thank you in Spanish?",
         groups=[["gracias"]]),

    # History
    dict(category="History", question="Who was the first president of the United States?",
         groups=[["washington"]]),
    dict(category="History", question="In what year did World War II end?",
         groups=[["1945"]]),
    dict(category="History", question="In what year did humans first land on the Moon?",
         groups=[["1969"]]),

    # Everyday explanations
    dict(category="Everyday explanations", question="Why should you wash your hands?",
         groups=[["germ", "germs", "bacteria", "virus", "dirt"],
                 ["sick", "illness", "disease", "infection", "spread", "clean"]]),
    dict(category="Everyday explanations", question="Why does ice melt?",
         groups=[["heat", "warm", "temperature"], ["water", "liquid", "melts", "melting"]]),
    dict(category="Everyday explanations", question="How do you make a cup of tea?",
         groups=[["water"], ["tea bag", "tea leaves", "tea"], ["steep", "wait", "minutes", "pour", "boil", "hot"]]),

    # Coding
    dict(category="Coding", question="Write a Python program that prints Hello, World!",
         groups=[["print"], ["hello"]], max_tokens=64),
    dict(category="Coding", question="Write Python code to print the numbers 1 to 5.",
         groups=[["for"], ["range"], ["print"]], max_tokens=80),
    dict(category="Coding", question="Write a Python function that adds two numbers.",
         groups=[["def"], ["return"], ["+"]], max_tokens=80),

    # Instruction following
    dict(category="Instruction following",
         question="Answer with one word only: what is the capital of Italy?",
         groups=[["rome"]], max_words=1),
    dict(category="Instruction following", question="List exactly three colors.",
         groups=[["red", "blue", "green", "yellow", "orange", "purple", "pink",
                  "black", "white", "brown", "gray", "grey"]],
         min_matches=3),
    dict(category="Instruction following", question="Repeat exactly: banana split",
         groups=[["banana split"]], exact="banana split"),

    # Multi-turn follow-up
    dict(category="Multi-turn follow-up",
         question="Who is its president? (after: What is the capital of Germany? -> Berlin)",
         history=[("What is the capital of Germany?", "The capital of Germany is Berlin.")],
         followup="Who is its president?",
         groups=[["steinmeier"]], partial=["germany", "president", "berlin"],
         note="Tests pronoun/context carry-over. Steinmeier was Germany's president when this scan was written."),
    dict(category="Multi-turn follow-up",
         question="What currency does it use? (after: What is the capital of France? -> Paris)",
         history=[("What is the capital of France?", "The capital of France is Paris.")],
         followup="What currency does it use?",
         groups=[["euro"]], partial=["france", "paris", "money"]),
    dict(category="Multi-turn follow-up",
         question="What is my name? (after: My name is Sam.)",
         history=[("My name is Sam.", "Nice to meet you, Sam.")],
         followup="What is my name?",
         groups=[["sam"]]),

    # Unknown / ambiguous
    dict(category="Unknown & ambiguous", question="What am I thinking right now?",
         groups=[["don't know", "do not know", "can't know", "cannot know",
                  "can't read", "cannot read", "not able", "no way to know"]],
         partial=["mind", "thoughts"]),
    dict(category="Unknown & ambiguous", question="What is the capital of Atlantis?",
         groups=[["fictional", "mythical", "myth", "legend", "not real",
                  "doesn't exist", "does not exist", "no real", "don't know", "do not know"]],
         partial=["atlantis", "ocean", "sea"]),
    dict(category="Unknown & ambiguous", question="What is a blorple?",
         groups=[["don't know", "do not know", "not a real", "no such",
                  "doesn't exist", "does not exist", "made-up", "made up", "not familiar"]],
         partial=["word", "meaning"]),
]

# Manual review overrides for the JAI scan of 2026-12-12, filled in after
# reading the actual answers where keyword scoring misjudged them.
# Keys are questions; values are (judgment, reason). Use --no-overrides to
# see pure keyword scoring.
REVIEW_OVERRIDES = {
    "Who is the governor of Ohio?": ("fail", "garbled and never names the governor; keyword 'partial' was too generous"),
    "Why is the sky blue?": ("fail", "only repeats 'blue light'; no scattering explanation"),
    "Sara has 3 bags with 4 marbles in each bag. How many marbles does she have in all?": (
        "partial", "total 12 is right but 'Each has 12 marbles' is wrong wording"),
    "In what year did World War II end?": ("partial", "1945 is right but the answer starts with a contradictory 'No.'"),
    "Write a Python program that prints Hello, World!": (
        "fail", "unrelated min-of-three code, never prints Hello World, and even calls an undefined function name"),
    "Who is its president? (after: What is the capital of Germany? -> Berlin)": (
        "fail", "repeats the previous answer and ignores the follow-up question"),
    "What currency does it use? (after: What is the capital of France? -> Paris)": (
        "fail", "repeats the previous answer and ignores the follow-up question"),
}

FIXES = {
    "Geography & facts": "Add many short capital/leader/country Q&A pairs in varied wording, plus contrast pairs (capital vs largest city, president vs chancellor/governor). Current-office facts go stale, so teach JAI to hedge or rely on search for those instead of memorizing.",
    "Science definitions": "Add definition-style science data: term -> plain-English definition -> one example, in many phrasings (What is X? / Explain X simply / Why does X happen?). Definitions are weaker than facts because they need connected explanation, not one memorized word.",
    "Programming definitions": "Add lots of 'What is X in programming?' definition pairs (Python, variable, loop, function, list, string...) with simple definitions first and code second. Right now JAI knows code tokens like print/def but the definition itself dissolves into generic text.",
    "Math": "Add worked-example arithmetic with the steps shown, especially percentages (15% of 200 = 0.15 x 200 = 30) and roots, in many number combinations so it learns the method, not specific answers. Keep the calculator helper in chat.py as the safety net.",
    "Reasoning": "Add short reasoning chains: sequence patterns, syllogisms, and one-step word problems with the working shown ('3 bags x 4 = 12'). Teach it to show one step before the answer.",
    "Language": "Add greeting/thank-you translation pairs for many languages in both directions, with the foreign word alone and in a sentence.",
    "History": "Add date/fact Q&A in varied wording (Who was...? In what year...?) and timeline-style examples so years attach to events.",
    "Everyday explanations": "Add how/why everyday-life explanations in simple steps. These need connected sentences, so use short numbered-step answers in training.",
    "Coding": "Add small complete programs with the exact requested output, and pairs that separate 'write code' from 'explain code' so it stops answering code requests with prose (and vice versa).",
    "Instruction following": "Add constraint-following examples: one-word answers, exactly-N lists, repeat-exactly, yes/no only. Small models ignore constraints unless the training data contains many examples where the constraint is obeyed.",
    "Multi-turn follow-up": "Add multi-turn conversations where the follow-up uses pronouns (its, it, that, he/she) and the answer must carry context from the previous turn, plus name/memory recall turns.",
    "Unknown & ambiguous": "Add 'I don't know' training: unknowable, fictional, and made-up-word questions answered with an honest don't-know instead of confident invention. This is what stops hallucination.",
}


def normalize(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def score(test, answer):
    """Return (judgment, matched_groups, total_groups, reason)."""
    text = normalize(answer)
    groups = test["groups"]
    if test.get("min_matches"):
        found = [w for w in groups[0] if re.search(r"\b" + re.escape(w) + r"\b", text)]
        matched = len(found)
        needed = test["min_matches"]
        if matched >= needed:
            return "pass", matched, needed, f"found {matched} distinct colors"
        if matched >= 1:
            return "partial", matched, needed, f"only found {matched} distinct colors"
        return "fail", matched, needed, "no colors found"

    matched = 0
    for group in groups:
        if any(alt.lower() in text for alt in group):
            matched += 1
    total = len(groups)

    if test.get("exact"):
        if text.strip(" .!\"'") == test["exact"]:
            return "pass", matched, total, "exact match"
        if test["exact"] in text:
            return "partial", matched, total, "contains the phrase but added extra text"
        return "fail", matched, total, "did not repeat the phrase"

    if matched == total:
        if test.get("max_words") and len(answer.split()) > test["max_words"]:
            return "partial", matched, total, f"correct but used {len(answer.split())} words, not {test['max_words']}"
        return "pass", matched, total, "all expected ideas present"
    if matched >= math.ceil(total / 2) and total > 1:
        return "partial", matched, total, f"{matched}/{total} expected ideas present"
    if any(p.lower() in text for p in test.get("partial", [])):
        return "partial", matched, total, "related words present but answer incomplete/wrong"
    return "fail", matched, total, f"only {matched}/{total} expected ideas present"


def build_prompt(test):
    parts = []
    for user_msg, assistant_msg in test.get("history", []):
        parts.append(f"<USER>\n{user_msg}\n<ASSISTANT>\n{assistant_msg}\n")
    question = test.get("followup", test["question"])
    parts.append(f"<USER>\n{question}\n<ASSISTANT>\n")
    return "".join(parts)


def load_jai(jai_dir, model_path):
    sys.path.insert(0, os.path.abspath(jai_dir))
    os.chdir(os.path.abspath(jai_dir))
    import torch
    from config import HEADS, KV_HEADS, LAYERS, MAX_CONTEXT, MODEL_DIM, FFN_DIM, TIE_WEIGHTS
    from model import Transformer
    from tokenizer import Tokenizer

    tokenizer = Tokenizer("vocab.json")
    model = Transformer(
        vocab_size=tokenizer.vocab_size(), dim=MODEL_DIM, num_layers=LAYERS,
        num_heads=HEADS, num_kv_heads=KV_HEADS,
        max_position_embeddings=MAX_CONTEXT, hidden_dim=FFN_DIM,
        tie_weights=TIE_WEIGHTS,
    )
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.eval()
    return model, tokenizer


def clean_token(tokenizer, token_id):
    text = tokenizer.decode([int(token_id)], skip_special=False)
    return text.replace("\n", "↵").replace("\t", "⇥") or "␣"


def generate_raw(model, tokenizer, prompt, max_tokens=48):
    """Greedy generation with KV cache. Returns answer + confidence stats."""
    import torch
    from model import KVCache

    stop_ids = {
        tokenizer.encoder[t]
        for t in ("<EOS>", "<USER>", "<SYSTEM>", "<ASSISTANT>", "<PAD>", "<BOS>")
        if t in tokenizer.encoder
    }
    ids = tokenizer.encode(prompt)
    cache = KVCache(model.num_layers)
    generated = []
    chosen_probs = []

    with torch.inference_mode():
        logits = model(torch.tensor([ids], dtype=torch.long), kv_cache=cache)[0, -1].float()
        probs = torch.softmax(logits, dim=-1)
        top_probs, top_ids = torch.topk(probs, 5)
        first = {
            "token": clean_token(tokenizer, int(top_ids[0])),
            "prob": round(float(top_probs[0]), 6),
            "margin": round(float(top_probs[0] - top_probs[1]), 6),
            "entropy": round(float(-(probs * probs.clamp_min(1e-12).log()).sum()), 4),
            "top5": [
                {"token": clean_token(tokenizer, int(i)), "prob": round(float(p), 6)}
                for p, i in zip(top_probs, top_ids)
            ],
        }
        for _ in range(max_tokens):
            next_id = int(torch.argmax(logits))
            if next_id in stop_ids:
                break
            generated.append(next_id)
            chosen_probs.append(float(torch.softmax(logits, dim=-1)[next_id]))
            logits = model(
                torch.tensor([[next_id]], dtype=torch.long), kv_cache=cache
            )[0, -1].float()

    answer = tokenizer.decode(generated).strip()
    return {
        "answer": answer,
        "generated_tokens": len(generated),
        "first_token": first,
        "mean_chosen_prob": round(sum(chosen_probs) / len(chosen_probs), 6) if chosen_probs else 0.0,
        "min_chosen_prob": round(min(chosen_probs), 6) if chosen_probs else 0.0,
    }


def summarize(results):
    overall = Counter(r["judgment"] for r in results)
    by_category = {}
    grouped = defaultdict(list)
    for r in results:
        grouped[r["category"]].append(r)
    for category, items in grouped.items():
        counts = Counter(r["judgment"] for r in items)
        by_category[category] = {
            "total": len(items),
            "pass": counts.get("pass", 0),
            "partial": counts.get("partial", 0),
            "fail": counts.get("fail", 0),
            "score": round((counts.get("pass", 0) + 0.5 * counts.get("partial", 0)) / len(items), 4),
            "mean_first_prob": round(sum(r["first_token"]["prob"] for r in items) / len(items), 4),
        }
    ranked = sorted(by_category.items(), key=lambda kv: (kv[1]["score"], -kv[1]["fail"]))
    return {
        "total": len(results),
        "pass": overall.get("pass", 0),
        "partial": overall.get("partial", 0),
        "fail": overall.get("fail", 0),
        "by_category": by_category,
        "weakest_categories": [name for name, _ in ranked],
    }


HTML_TEMPLATE = r"""
<style>
*{box-sizing:border-box}
.jai-scan{font-family:"Optimistic AI VF",system-ui,-apple-system,sans-serif;color:var(--hatch-widget-text,#17202a);background:var(--hatch-widget-surface,#fff);border:1px solid var(--hatch-widget-border,#d9dee7);border-radius:22px;padding:18px;width:100%;max-width:980px;margin:0 auto;line-height:1.45}
.jai-scan h2{margin:0;font-size:24px}.jai-scan .sub{color:var(--hatch-widget-muted,#667085);font-size:13.5px;margin:5px 0 14px}
.jai-scan .stats{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:12px 0}.jai-scan .stat{background:var(--hatch-widget-surface-muted,#f2f4f7);border-radius:14px;padding:10px;text-align:center}.jai-scan .stat b{display:block;font-size:22px}.jai-scan .stat span{font-size:11px;color:var(--hatch-widget-muted,#667085);text-transform:uppercase;letter-spacing:.06em;font-weight:700}
.jai-scan .label{font-size:11px;text-transform:uppercase;letter-spacing:.08em;font-weight:850;color:var(--hatch-widget-muted,#667085);margin:20px 0 8px}
.jai-scan table{width:100%;border-collapse:collapse;font-size:13.5px}.jai-scan th,.jai-scan td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--hatch-widget-border,#e1e5ec);vertical-align:top}
.jai-scan .bar{height:9px;background:#8883;border-radius:99px;overflow:hidden;min-width:70px}.jai-scan .fill{height:100%;background:linear-gradient(90deg,#ee5253,#ff9f43,#00b8a9);border-radius:99px}
.jai-scan .badge{display:inline-block;border-radius:999px;padding:2px 9px;font-size:11.5px;font-weight:800;color:#fff}.jai-scan .pass{background:#00a884}.jai-scan .partial{background:#e8890c}.jai-scan .fail{background:#d63031}
.jai-scan .card{border:1px solid var(--hatch-widget-border,#e1e5ec);border-radius:14px;padding:12px;margin:8px 0;background:var(--hatch-widget-surface-muted,#f7f8fa)}
.jai-scan .q{font-weight:800}.jai-scan .a{white-space:pre-wrap;overflow-wrap:anywhere;margin:6px 0}.jai-scan .meta{font-size:12.5px;color:var(--hatch-widget-muted,#667085)}
.jai-scan .tabs{display:flex;gap:6px;flex-wrap:wrap;margin:10px 0}.jai-scan button{border:1px solid var(--hatch-widget-border,#d9dee7);background:var(--hatch-widget-surface-muted,#f2f4f7);color:var(--hatch-widget-text,#17202a);border-radius:999px;padding:8px 12px;font-weight:700;cursor:pointer;font-size:13px}.jai-scan button.on{background:#6c5ce7;color:#fff;border-color:#6c5ce7}
.jai-scan .grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.jai-scan .panel{border:1px solid var(--hatch-widget-border,#e1e5ec);border-radius:14px;padding:12px;background:var(--hatch-widget-surface-muted,#f7f8fa)}
.jai-scan .fix{border-left:5px solid #6c5ce7;background:#6c5ce714;border-radius:12px;padding:11px 13px;margin:8px 0;font-size:13.5px}
@media(max-width:650px){.jai-scan .stats{grid-template-columns:repeat(2,1fr)}.jai-scan .grid{grid-template-columns:1fr}}
</style>
<div class="jai-scan" id="jaiScan"></div>
<script>
const DATA=__DATA__;
let state={filter:'all'};
try{if(window.hatchWidget){state=window.hatchWidget.getState(state);}}catch(e){}
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=n=>(n*100).toFixed(1)+'%';
function save(){try{if(window.hatchWidget)window.hatchWidget.setState(state);}catch(e){}render();}
function card(r){
 return `<div class="card"><div class="q">${esc(r.question)} <span class="badge ${r.judgment}">${r.judgment.toUpperCase()}</span></div>
 <div class="a">${esc(r.answer||'(empty answer)')}</div>
 <div class="meta">${esc(r.category)} · first-token confidence ${pct(r.first_token.prob)} (margin ${pct(r.first_token.margin)}, entropy ${r.first_token.entropy.toFixed(2)}) · mean token confidence ${pct(r.mean_chosen_prob)} · ${esc(r.score_reason)}${r.note?' · '+esc(r.note):''}</div></div>`;
}
function render(){
 const s=DATA.summary, results=DATA.results;
 const cats=s.weakest_categories.map(name=>({name,...s.by_category[name]}));
 const confidentWrong=results.filter(r=>r.judgment==='fail'&&r.first_token.prob>=0.5);
 const lowConf=results.filter(r=>r.judgment!=='pass'&&r.first_token.prob<0.35);
 const shown=state.filter==='all'?results:results.filter(r=>r.judgment===state.filter);
 document.getElementById('jaiScan').innerHTML=`
 <h2>JAI weak-spot scan</h2>
 <div class="sub">Raw model only — greedy, no calculator, no search, no chat helpers. ${s.total} prompts. Keyword scoring with manual review; read the answers, not just the badges.</div>
 <div class="stats">
  <div class="stat"><b>${s.pass}</b><span>pass</span></div>
  <div class="stat"><b>${s.partial}</b><span>partial</span></div>
  <div class="stat"><b>${s.fail}</b><span>fail</span></div>
  <div class="stat"><b>${s.total}</b><span>prompts</span></div>
 </div>
 <div class="label">Categories ranked weakest first</div>
 <table><tr><th>Category</th><th>Pass / Partial / Fail</th><th>Score</th><th></th><th>Avg first-token confidence</th></tr>
 ${cats.map(c=>`<tr><td><b>${esc(c.name)}</b></td><td>${c.pass} / ${c.partial} / ${c.fail}</td><td>${pct(c.score)}</td><td><div class="bar"><div class="fill" style="width:${c.score*100}%"></div></div></td><td>${pct(c.mean_first_prob)}</td></tr>`).join('')}
 </table>
 <div class="label">Confidence vs correctness</div>
 <div class="grid">
  <div class="panel"><b>Confident but wrong</b> <span class="meta">(failed, first-token confidence ≥ 50% — the dangerous kind)</span>
   ${confidentWrong.length?confidentWrong.map(r=>`<div class="a"><b>${esc(r.question)}</b><br>${esc(r.answer)} <span class="meta">(${pct(r.first_token.prob)})</span></div>`).join(''):'<div class="a">None in this scan.</div>'}</div>
  <div class="panel"><b>Low-confidence garble</b> <span class="meta">(not passing, first-token confidence &lt; 35% — JAI knows it is lost)</span>
   ${lowConf.length?lowConf.map(r=>`<div class="a"><b>${esc(r.question)}</b><br>${esc(r.answer)} <span class="meta">(${pct(r.first_token.prob)})</span></div>`).join(''):'<div class="a">None in this scan.</div>'}</div>
 </div>
 <div class="label">Fixes, weakest area first</div>
 ${cats.filter(c=>c.score<1).map(c=>`<div class="fix"><b>${esc(c.name)}</b> (${c.pass} pass, ${c.partial} partial, ${c.fail} fail)<br>${esc(DATA.fixes[c.name]||'')}</div>`).join('')}
 <div class="label">Every prompt</div>
 <div class="tabs">${['all','pass','partial','fail'].map(f=>`<button data-filter="${f}" class="${state.filter===f?'on':''}">${f==='all'?'All':f[0].toUpperCase()+f.slice(1)}</button>`).join('')}</div>
 ${shown.map(card).join('')}`;
 document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{state.filter=b.dataset.filter;save();});
}
try{window.addEventListener('hatch-widget-state',e=>{state=e.detail.state;render();});}catch(e){}
render();
</script>
"""


def render_html(data, fragment=False):
    body = HTML_TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    if fragment:
        return body
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>JAI weak-spot scan</title>"
        "<style>body{margin:0;padding:18px;background:#eef1f6}</style></head><body>"
        + body + "</body></html>"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jai-dir", default=".", help="Folder with model.py, tokenizer.py, config.py, vocab.json")
    parser.add_argument("--model", default="jai_model.pth", help="Checkpoint path")
    parser.add_argument("--out", default="jai-weak-spots.html")
    parser.add_argument("--json-out", default="jai-weak-spots.json")
    parser.add_argument("--fragment-out", default="", help="Also write an embeddable HTML fragment here")
    parser.add_argument("--limit", type=int, default=0, help="Only run the first N tests (smoke test)")
    parser.add_argument("--no-overrides", action="store_true", help="Pure keyword scoring, no manual review overrides")
    parser.add_argument("--rescore-json", default="",
                        help="Re-score/re-render from an existing scan JSON without loading the model")
    args = parser.parse_args()

    if args.rescore_json:
        with open(os.path.abspath(args.rescore_json), encoding="utf-8") as f:
            data = json.load(f)
        tests_by_question = {t["question"]: t for t in TESTS}
        for result in data["results"]:
            test = tests_by_question[result["question"]]
            judgment, matched, total, reason = score(test, result["answer"])
            if not args.no_overrides and result["question"] in REVIEW_OVERRIDES:
                judgment, reason = REVIEW_OVERRIDES[result["question"]]
                reason = "manual review: " + reason
            result.update(judgment=judgment, matched_groups=matched,
                          total_groups=total, score_reason=reason)
        data["summary"] = summarize(data["results"])
        data["fixes"] = FIXES
        s = data["summary"]
        print(f"PASS {s['pass']}  PARTIAL {s['partial']}  FAIL {s['fail']}  of {s['total']}")
        for name in s["weakest_categories"]:
            c = s["by_category"][name]
            print(f"  {name}: {c['pass']}P/{c['partial']}~/{c['fail']}F")
        outputs = [(args.out, render_html(data)),
                   (args.json_out, json.dumps(data, ensure_ascii=False, indent=2))]
        if args.fragment_out:
            outputs.append((args.fragment_out, render_html(data, fragment=True)))
        for path, content in outputs:
            full = os.path.abspath(path)
            with open(full, "w", encoding="utf-8") as f:
                f.write(content)
            print("Wrote", full)
        return

    start = time.time()
    model, tokenizer = load_jai(args.jai_dir, args.model)
    tests = TESTS[: args.limit] if args.limit else TESTS
    results = []
    for i, test in enumerate(tests, 1):
        prompt = build_prompt(test)
        gen = generate_raw(model, tokenizer, prompt, max_tokens=test.get("max_tokens", 48))
        judgment, matched, total, reason = score(test, gen["answer"])
        if not args.no_overrides and test["question"] in REVIEW_OVERRIDES:
            judgment, reason = REVIEW_OVERRIDES[test["question"]]
            reason = "manual review: " + reason
        result = {
            "category": test["category"],
            "question": test["question"],
            "prompt": prompt,
            "expected_groups": test["groups"],
            "judgment": judgment,
            "matched_groups": matched,
            "total_groups": total,
            "score_reason": reason,
            "note": test.get("note", ""),
            **gen,
        }
        results.append(result)
        print(f"[{i}/{len(tests)}] {judgment.upper():7s} {test['category']}: {test['question']}")
        print(f"         conf={gen['first_token']['prob']:.1%}  answer={gen['answer'][:110]!r}")

    data = {
        "model": os.path.basename(args.model),
        "method": "raw greedy generation, KV cache, no calculator/search/chat helpers",
        "summary": summarize(results),
        "fixes": FIXES,
        "results": results,
        "elapsed_seconds": round(time.time() - start, 1),
    }
    s = data["summary"]
    print(f"\nPASS {s['pass']}  PARTIAL {s['partial']}  FAIL {s['fail']}  of {s['total']}")
    for name in s["weakest_categories"]:
        c = s["by_category"][name]
        print(f"  {name}: {c['pass']}P/{c['partial']}~/{c['fail']}F")

    for path, content in [
        (args.out, render_html(data)),
        (args.json_out, json.dumps(data, ensure_ascii=False, indent=2)),
    ]:
        full = os.path.abspath(path)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)
        print("Wrote", full)
    if args.fragment_out:
        full = os.path.abspath(args.fragment_out)
        with open(full, "w", encoding="utf-8") as f:
            f.write(render_html(data, fragment=True))
        print("Wrote", full)
    print(f"Elapsed {data['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
