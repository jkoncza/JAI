#!/usr/bin/env python3
"""Build an interactive visual from JAI's real weights and activations.

Copy this file into your JAI folder, then run:
    python jai_brain_visualizer.py
or with your own questions:
    python jai_brain_visualizer.py "What is the capital of France?" "What is Python?"

It writes jai_brain.html. Open that file in a browser.
The numbers are read from the actual checkpoint: attention weights,
layer-by-layer next-token guesses (logit lens), feed-forward neuron
activations, final probabilities, and greedy generated text.
"""
import argparse
import html
import json
import math
import os
import sys

DEFAULT_PROMPTS = [
    "What is the capital of France?",
    "What is 87 + 15?",
    "What is Python?",
]


def clean_token(tokenizer, token_id):
    text = tokenizer.decode([int(token_id)], skip_special=False)
    if text == "\n":
        return "↵"
    if text == " ":
        return "␣"
    return text.replace("\n", "↵").replace("\t", "⇥")


def top_tokens(tokenizer, logits, count=8):
    import torch

    probs = torch.softmax(logits.float(), dim=-1)
    values, ids = torch.topk(probs, count)
    return [
        {
            "id": int(i),
            "token": clean_token(tokenizer, int(i)),
            "prob": round(float(v), 6),
        }
        for v, i in zip(values, ids)
    ]


def entropy(probabilities):
    return float(-(probabilities * probabilities.clamp_min(1e-12).log()).sum())


def load_jai(jai_dir, model_path):
    sys.path.insert(0, os.path.abspath(jai_dir))
    os.chdir(os.path.abspath(jai_dir))

    import torch
    from config import HEADS, KV_HEADS, LAYERS, MAX_CONTEXT, MODEL_DIM, FFN_DIM, TIE_WEIGHTS
    from model import Transformer
    from tokenizer import Tokenizer

    tokenizer = Tokenizer("vocab.json")
    model = Transformer(
        vocab_size=tokenizer.vocab_size(),
        dim=MODEL_DIM,
        num_layers=LAYERS,
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        max_position_embeddings=MAX_CONTEXT,
        hidden_dim=FFN_DIM,
        tie_weights=TIE_WEIGHTS,
    )
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.eval()
    return model, tokenizer


def inspect_prompt(model, tokenizer, question):
    import torch
    import torch.nn.functional as F
    from model import apply_rotary_pos_emb

    prompt = f"<USER>\n{question}\n<ASSISTANT>\n"
    ids = tokenizer.encode(prompt)
    input_ids = torch.tensor([ids], dtype=torch.long)
    tokens = [clean_token(tokenizer, i) for i in ids]

    with torch.no_grad():
        x = model.embed_tokens(input_ids)
        layer_data = []

        def lens(hidden):
            return top_tokens(tokenizer, model.lm_head(model.norm(hidden[0, -1])), 5)

        embedding_lens = lens(x)

        for layer_index, block in enumerate(model.layers):
            residual_before = x.clone()

            # Attention, expanded so the real attention weights can be saved.
            attn_input = block.attn_norm(x)
            attn = block.attn
            seq_len = x.shape[1]
            q = attn.q_proj(attn_input).view(1, seq_len, attn.num_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(attn_input).view(1, seq_len, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(attn_input).view(1, seq_len, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
            q = attn.q_norm(q)
            k = attn.k_norm(k)
            cos, sin = model.rotary_emb(x, seq_len)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if attn.num_queries_per_kv > 1:
                k = k.repeat_interleave(attn.num_queries_per_kv, dim=1)
                v = v.repeat_interleave(attn.num_queries_per_kv, dim=1)

            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(attn.head_dim)
            causal = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal, float("-inf"))
            attention = torch.softmax(scores.float(), dim=-1)[0]  # heads, query, key
            attn_output = torch.matmul(attention.to(v.dtype), v)
            attn_output = attn_output.transpose(1, 2).contiguous().view(1, seq_len, -1)
            attn_contribution = attn.o_proj(attn_output)
            x = x + attn_contribution

            # Feed-forward network, expanded to expose its hidden neurons.
            ffn_input = block.ffn_norm(x)
            hidden = F.silu(block.ffn.w1(ffn_input)) * block.ffn.w3(ffn_input)
            ffn_contribution = block.ffn.w2(hidden)
            x = x + ffn_contribution

            last_hidden = hidden[0, -1].float()
            top_values, top_ids = torch.topk(last_hidden.abs(), 10)
            avg_attention = attention.mean(dim=0)
            last_attention = avg_attention[-1]
            head_last = attention[:, -1, :]

            layer_data.append(
                {
                    "layer": layer_index + 1,
                    "lens": lens(x),
                    "residual_norm": round(float(x[0, -1].float().norm()), 3),
                    "attention_change": round(float(attn_contribution[0, -1].float().norm()), 3),
                    "ffn_change": round(float(ffn_contribution[0, -1].float().norm()), 3),
                    "attention_entropy": round(entropy(last_attention), 3),
                    "attention": [
                        [round(float(n), 5) for n in row] for row in avg_attention.tolist()
                    ],
                    "head_attention_last": [
                        [round(float(n), 5) for n in row] for row in head_last.tolist()
                    ],
                    "head_focus": [
                        {
                            "head": h + 1,
                            "token": tokens[int(torch.argmax(head_last[h]))],
                            "weight": round(float(torch.max(head_last[h])), 5),
                            "entropy": round(entropy(head_last[h]), 3),
                        }
                        for h in range(attention.shape[0])
                    ],
                    "neurons": [
                        {
                            "id": int(i),
                            "value": round(float(last_hidden[int(i)]), 4),
                        }
                        for i in top_ids
                    ],
                    "active_neurons": int((last_hidden.abs() > 0.1).sum()),
                    "total_neurons": int(last_hidden.numel()),
                }
            )

        final_logits = model.lm_head(model.norm(x))[0, -1]
        reference_logits = model(input_ids)[0, -1]
        max_difference = float((final_logits - reference_logits).abs().max())

        # Raw greedy generation: no calculator, search, or chat helpers.
        generated_ids = []
        running = list(ids)
        eos_id = tokenizer.encoder.get("<EOS>")
        for _ in range(36):
            logits = model(torch.tensor([running], dtype=torch.long))[0, -1]
            next_id = int(torch.argmax(logits))
            if next_id == eos_id:
                break
            generated_ids.append(next_id)
            running.append(next_id)
            if tokenizer.decode(generated_ids).count("\n\n"):
                break
        generated = tokenizer.decode(generated_ids).strip()

        # Nearest embedding neighbours for the most meaningful prompt token.
        content_positions = [
            i for i, token in enumerate(tokens)
            if token.strip(" ?.!↵␣").isalnum() and len(token.strip()) > 1
            and token.strip() not in {"<USER>", "<ASSISTANT>", "What", "what", "is", "the", "of"}
        ]
        digit_positions = [i for i, token in enumerate(tokens) if any(ch.isdigit() for ch in token)]
        focus_pos = (
            content_positions[-1] if content_positions
            else digit_positions[-1] if digit_positions
            else len(tokens) - 1
        )
        # Centre embeddings first: raw JAI embeddings share a large common
        # direction, which otherwise makes almost every word look similar.
        raw_embeddings = model.embed_tokens.weight.float()
        embeddings = F.normalize(raw_embeddings - raw_embeddings.mean(dim=0, keepdim=True), dim=-1)
        similarities = embeddings @ embeddings[ids[focus_pos]]
        neighbours = []
        for value, token_id in zip(*torch.topk(similarities, 80)):
            token_id = int(token_id)
            if token_id == ids[focus_pos]:
                continue
            text = clean_token(tokenizer, token_id).strip()
            focus_is_digit = any(ch.isdigit() for ch in tokens[focus_pos])
            if focus_is_digit:
                if not any(ch.isdigit() for ch in text):
                    continue
            elif len(text) < 2 or not any(ch.isalpha() for ch in text):
                continue
            if text.startswith("<"):
                continue
            neighbours.append({"token": text, "similarity": round(float(value), 4)})
            if len(neighbours) == 8:
                break

    return {
        "question": question,
        "prompt": prompt,
        "tokens": tokens,
        "token_ids": ids,
        "embedding_lens": embedding_lens,
        "layers": layer_data,
        "final": top_tokens(tokenizer, final_logits, 10),
        "generated": generated,
        "generated_tokens": [clean_token(tokenizer, i) for i in generated_ids],
        "focus_token": tokens[focus_pos].strip(),
        "neighbours": neighbours,
        "verification_max_logit_difference": max_difference,
    }


def model_stats(model):
    import torch

    total = sum(p.numel() for p in model.parameters())
    embedding = model.embed_tokens.weight.numel()
    layer_params = []
    for block in model.layers:
        layer_params.append(sum(p.numel() for p in block.parameters()))
    return {
        "parameters": int(total),
        "embedding_parameters": int(embedding),
        "parameters_per_layer": int(layer_params[0]),
        "layers": len(model.layers),
        "heads": model.num_heads,
        "dim": int(model.embed_tokens.weight.shape[1]),
        "vocab": int(model.embed_tokens.weight.shape[0]),
        "ffn_neurons": int(model.layers[0].ffn.w1.weight.shape[0]),
    }


HTML_TEMPLATE = r"""
<style>
*{box-sizing:border-box}
.jai-brain{font-family:"Optimistic AI VF",system-ui,-apple-system,sans-serif;color:var(--hatch-widget-text,#17202a);background:var(--hatch-widget-surface,#fff);border:1px solid var(--hatch-widget-border,#d9dee7);border-radius:22px;padding:18px;width:100%;max-width:980px;margin:0 auto;line-height:1.4}
.jai-brain h2{margin:0;font-size:24px}.jai-brain .sub{color:var(--hatch-widget-muted,#667085);font-size:13.5px;margin:5px 0 14px}
.jai-brain .stats{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:12px 0}.jai-brain .stat{background:var(--hatch-widget-surface-muted,#f2f4f7);border-radius:14px;padding:10px;text-align:center}.jai-brain .stat b{display:block;font-size:18px}.jai-brain .stat span{font-size:11px;color:var(--hatch-widget-muted,#667085);text-transform:uppercase;letter-spacing:.06em;font-weight:700}
.jai-brain .tabs,.jai-brain .layer-tabs,.jai-brain .head-tabs{display:flex;gap:6px;flex-wrap:wrap;margin:10px 0}.jai-brain button{border:1px solid var(--hatch-widget-border,#d9dee7);background:var(--hatch-widget-surface-muted,#f2f4f7);color:var(--hatch-widget-text,#17202a);border-radius:999px;padding:8px 11px;font-weight:700;cursor:pointer;font-size:13px}.jai-brain button.on{background:#6c5ce7;color:white;border-color:#6c5ce7}
.jai-brain .label{font-size:11px;text-transform:uppercase;letter-spacing:.08em;font-weight:850;color:var(--hatch-widget-muted,#667085);margin:18px 0 8px}
.jai-brain .answer{background:linear-gradient(135deg,#6c5ce71c,#00b8a91c);border:1px solid #6c5ce755;border-radius:16px;padding:13px;font-size:16px}.jai-brain .answer b{color:#6c5ce7}
.jai-brain .tokens{display:flex;flex-wrap:wrap;gap:6px}.jai-brain .tok{border-radius:10px;padding:7px 9px;border:1px solid #6c5ce766;font-weight:750;font-size:13px;white-space:pre-wrap}.jai-brain .tok small{display:block;font-size:10px;font-weight:600;opacity:.75}
.jai-brain .grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.jai-brain .panel{background:var(--hatch-widget-surface-muted,#f7f8fa);border:1px solid var(--hatch-widget-border,#e1e5ec);border-radius:16px;padding:13px;min-width:0}
.jai-brain .row{display:grid;grid-template-columns:minmax(64px,1fr) 2fr 52px;gap:8px;align-items:center;font-size:13px;margin:6px 0}.jai-brain .bar{height:10px;background:#8883;border-radius:99px;overflow:hidden}.jai-brain .fill{height:100%;background:linear-gradient(90deg,#6c5ce7,#00b8a9);border-radius:99px}.jai-brain .fill.orange{background:linear-gradient(90deg,#ff9f43,#ee5253)}
.jai-brain .journey{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}.jai-brain .layer-card{border:1px solid var(--hatch-widget-border,#d9dee7);background:var(--hatch-widget-surface,#fff);border-radius:14px;padding:10px;cursor:pointer;text-align:left;width:100%}.jai-brain .layer-card.on{outline:3px solid #6c5ce766;border-color:#6c5ce7}.jai-brain .layer-card small{color:var(--hatch-widget-muted,#667085);display:block}.jai-brain .layer-card .guess{font-size:17px;font-weight:850;margin:3px 0;overflow-wrap:anywhere}
.jai-brain .heat{display:grid;gap:2px;overflow-x:auto;padding-bottom:4px}.jai-brain .cell{min-width:17px;height:17px;border-radius:3px;background:#6c5ce7}.jai-brain .heat-labels{font-size:10px;color:var(--hatch-widget-muted,#667085);display:flex;justify-content:space-between}
.jai-brain .heads{display:grid;grid-template-columns:repeat(2,1fr);gap:6px;font-size:12.5px}.jai-brain .head{background:var(--hatch-widget-surface,#fff);border:1px solid var(--hatch-widget-border,#e1e5ec);border-radius:11px;padding:8px}
.jai-brain .note{font-size:13px;color:var(--hatch-widget-muted,#667085);background:var(--hatch-widget-surface-muted,#f2f4f7);border-radius:14px;padding:12px;margin-top:16px}.jai-brain .diag{border-left:5px solid #ff9f43;background:#ff9f4318;border-radius:12px;padding:12px;font-size:13.5px;margin-top:12px}
@media(max-width:650px){.jai-brain .stats{grid-template-columns:repeat(2,1fr)}.jai-brain .grid{grid-template-columns:1fr}.jai-brain .journey{grid-template-columns:repeat(2,1fr)}}
</style>
<div class="jai-brain" id="jaiBrain"></div>
<script>
const DATA=__DATA__;
let state={prompt:0,layer:7,head:-1};
try{if(window.hatchWidget){state=window.hatchWidget.getState(state);}}catch(e){}
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=n=>(n*100).toFixed(n<.01?2:1)+'%';
const fmt=n=>n.toLocaleString('en-US');
function save(){try{if(window.hatchWidget)window.hatchWidget.setState(state);}catch(e){}render();}
function bars(items,max){return items.map(x=>`<div class="row"><span>${esc(x.token)}</span><div class="bar"><div class="fill" style="width:${Math.max(1,x.prob/max*100)}%"></div></div><b>${pct(x.prob)}</b></div>`).join('');}
function diagnosis(p){
 const first=p.layers.findIndex(l=>l.lens[0].token===p.final[0].token)+1;
 const conf=p.final[0].prob;
 let text='';
 if(conf>.65)text=`JAI is fairly confident here. Its final top token first becomes the leading guess at layer ${first||'—'}.`;
 else if(conf>.3)text=`JAI is only moderately confident. The winning idea appears at layer ${first||'—'}, but competing answers are still close.`;
 else text=`This is a weak/uncertain spot: the top token has only ${pct(conf)} probability, so small changes can make JAI derail or garble.`;
 const entropy=p.layers[state.layer].attention_entropy;
 text+=` In layer ${state.layer+1}, attention entropy is ${entropy.toFixed(2)} — ${entropy<1?'very focused':entropy<2?'focused on a few tokens':'spread across many tokens'}.`;
 return text;
}
function render(){
 const p=DATA.prompts[state.prompt], layer=p.layers[state.layer], s=DATA.stats;
 const lastAttn=state.head<0?layer.attention[layer.attention.length-1]:layer.head_attention_last[state.head];
 const maxAttn=Math.max(...lastAttn,.001), maxFinal=Math.max(...p.final.map(x=>x.prob));
 const neuronMax=Math.max(...layer.neurons.map(x=>Math.abs(x.value)),.001);
 document.getElementById('jaiBrain').innerHTML=`
 <h2>JAI's actual brain</h2>
 <div class="sub">Real numbers from the finished checkpoint — not a movie hologram. Attention heatmaps, layer guesses, neuron activations, and final probabilities.</div>
 <div class="stats">
  <div class="stat"><b>${(s.parameters/1e6).toFixed(1)}M</b><span>weights</span></div>
  <div class="stat"><b>${s.layers} layers</b><span>${s.heads} heads each</span></div>
  <div class="stat"><b>${s.dim}</b><span>numbers per token</span></div>
  <div class="stat"><b>${fmt(s.vocab)}</b><span>vocabulary tokens</span></div>
 </div>
 <div class="tabs">${DATA.prompts.map((x,i)=>`<button data-prompt="${i}" class="${i===state.prompt?'on':''}">${esc(x.question)}</button>`).join('')}</div>
 <div class="answer"><b>JAI raw answer:</b> ${esc(p.generated||'(empty)')}<div style="font-size:12px;opacity:.75;margin-top:5px">Greedy generation from the model alone — no calculator, search, or chat helper.</div></div>
 <div class="label">1 · Tokens JAI actually sees</div>
 <div class="tokens">${p.tokens.map((t,i)=>`<span class="tok" style="background:rgba(108,92,231,${.06+lastAttn[i]/maxAttn*.5})">${esc(t)}<small>${pct(lastAttn[i])} attention</small></span>`).join('')}</div>
 <div class="label">2 · Pick a layer — what is JAI guessing at that depth?</div>
 <div class="journey">${p.layers.map((l,i)=>`<button class="layer-card ${i===state.layer?'on':''}" data-layer="${i}"><small>Layer ${l.layer} top guess</small><div class="guess">${esc(l.lens[0].token)}</div><small>${pct(l.lens[0].prob)} · signal size ${l.residual_norm}</small></button>`).join('')}</div>
 <div class="diag"><b>What this tells us:</b> ${diagnosis(p)}</div>
 <div class="grid">
  <div class="panel"><div class="label" style="margin-top:0">Layer ${layer.layer} next-token guesses</div>${bars(layer.lens,Math.max(...layer.lens.map(x=>x.prob)))}
   <div class="note">This is a “logit lens”: reading the unfinished thought at this layer as if it had to answer now. Early layers often guess grammar; later layers should settle on meaning.</div></div>
  <div class="panel"><div class="label" style="margin-top:0">Final answer probabilities</div>${bars(p.final.slice(0,8),maxFinal)}</div>
 </div>
 <div class="label">3 · Attention in layer ${layer.layer}</div>
 <div class="head-tabs"><button data-head="-1" class="${state.head<0?'on':''}">All heads averaged</button>${layer.head_focus.map(h=>`<button data-head="${h.head-1}" class="${state.head===h.head-1?'on':''}">Head ${h.head}</button>`).join('')}</div>
 <div class="grid">
  <div class="panel"><div class="label" style="margin-top:0">Attention heatmap</div>
   <div class="heat" style="grid-template-columns:repeat(${p.tokens.length},1fr)">${layer.attention.flatMap(row=>row.map(v=>`<div class="cell" title="${pct(v)}" style="opacity:${.06+v*.94}"></div>`)).join('')}</div>
   <div class="heat-labels"><span>rows = token asking</span><span>columns = token being read</span></div>
   <div class="note">Bright squares mean “pay attention to that earlier token.” The empty top-right triangle is normal: JAI cannot look into the future.</div></div>
  <div class="panel"><div class="label" style="margin-top:0">What each head focuses on</div>
   <div class="heads">${layer.head_focus.map(h=>`<div class="head"><b>Head ${h.head}</b><br>→ ${esc(h.token)} (${pct(h.weight)})<br><span style="opacity:.7">focus score ${h.entropy.toFixed(2)}</span></div>`).join('')}</div></div>
 </div>
 <div class="grid">
  <div class="panel"><div class="label" style="margin-top:0">Strongest memory neurons · layer ${layer.layer}</div>
   ${layer.neurons.map(n=>`<div class="row"><span>#${n.id}</span><div class="bar"><div class="fill ${n.value<0?'orange':''}" style="width:${Math.abs(n.value)/neuronMax*100}%"></div></div><b>${n.value.toFixed(2)}</b></div>`).join('')}
   <div class="note">${fmt(layer.active_neurons)} of ${fmt(layer.total_neurons)} feed-forward neurons are noticeably active for the final prompt token. These are where learned patterns/facts are stored as numbers.</div></div>
  <div class="panel"><div class="label" style="margin-top:0">Words near “${esc(p.focus_token)}” inside JAI</div>
   ${p.neighbours.map(n=>`<div class="row"><span>${esc(n.token)}</span><div class="bar"><div class="fill" style="width:${Math.max(2,n.similarity*100)}%"></div></div><b>${n.similarity.toFixed(2)}</b></div>`).join('')}
   <div class="note">Nearest token embeddings. If unrelated words appear here, JAI's internal word map is muddled in that area — a clue for what training data needs strengthening.</div></div>
 </div>
 <div class="note"><b>How to use this for improvement:</b> compare a good prompt with a bad one. Look for the layer where the correct guess disappears, confidence collapses, attention stops focusing on the important word, or nearby-word meanings look wrong. That tells us whether the fix is more/better data, longer training, or a bigger model.</div>`;
 document.querySelectorAll('[data-prompt]').forEach(b=>b.onclick=()=>{state.prompt=+b.dataset.prompt;save();});
 document.querySelectorAll('[data-layer]').forEach(b=>b.onclick=()=>{state.layer=+b.dataset.layer;save();});
 document.querySelectorAll('[data-head]').forEach(b=>b.onclick=()=>{state.head=+b.dataset.head;save();});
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
        "<title>JAI's actual brain</title>"
        "<style>body{margin:0;padding:18px;background:#eef1f6}</style></head><body>"
        + body
        + "</body></html>"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompts", nargs="*", help="Questions to inspect")
    parser.add_argument("--jai-dir", default=".", help="Folder containing model.py, tokenizer.py, config.py, vocab.json")
    parser.add_argument("--model", default="jai_model.pth", help="Checkpoint path")
    parser.add_argument("--out", default="jai_brain.html")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--fragment", action="store_true", help="Write an embeddable HTML fragment")
    parser.add_argument("--fragment-out", default="", help="Also write an embeddable HTML fragment here")
    args = parser.parse_args()

    model, tokenizer = load_jai(args.jai_dir, args.model)
    prompts = args.prompts or DEFAULT_PROMPTS
    data = {
        "stats": model_stats(model),
        "prompts": [inspect_prompt(model, tokenizer, prompt) for prompt in prompts],
    }
    for prompt in data["prompts"]:
        print(prompt["question"], "->", prompt["generated"])
        print("  manual-forward check:", prompt["verification_max_logit_difference"])

    out_path = os.path.abspath(args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(render_html(data, fragment=args.fragment))
    print("Wrote", out_path)

    if args.fragment_out:
        fragment_path = os.path.abspath(args.fragment_out)
        with open(fragment_path, "w", encoding="utf-8") as f:
            f.write(render_html(data, fragment=True))
        print("Wrote", fragment_path)

    if args.json_out:
        json_path = os.path.abspath(args.json_out)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print("Wrote", json_path)


if __name__ == "__main__":
    main()
