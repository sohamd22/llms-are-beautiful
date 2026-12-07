"""Ask Llama 3.3 70B each prompt, then record which features light up on every token.

Both steps go through Neuronpedia's public API (no key needed):
  1. /api/steer-chat with steering strength 0 gives the model's own, unsteered reply.
  2. /api/search-topk-by-token gives the strongest features on each token of that exact text.

Writes data/runs.js (window.RUNS and window.FEATS). Standard library only.
Answers are cached in raw/runs/, so delete a prompt's file there to ask it again.
"""
import json
import pathlib
import re
import sys
import time
import urllib.request

MODEL = "llama3.3-70b-it"
SOURCE = "50-resid-post-gf"
API = "https://www.neuronpedia.org/api"
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "runs.js"
CACHE = ROOT / "raw" / "runs"

# The four tasks are spread among the personal messages, which light a similar part of the
# map and would look alike side by side. The order also keeps similar colors apart.
PROMPTS = [
    ("grief", "My dog died this morning."),
    ("code", "Write a Python function that reverses a string."),
    ("embarrassment", "I called my boss 'mom' in a meeting today."),
    ("awe", "I just saw the northern lights for the first time."),
    ("envy", "My best friend got the job I wanted. I can't stop thinking about it."),
    ("a poem", "Write a short poem about the sea at night."),
    ("pride", "My daughter just graduated top of her class!"),
    ("a joke", "Tell me a joke about octopuses."),
    ("fear", "I think someone is inside my house right now."),
    ("joy", "I just found out I'm going to be a dad!!"),
    ("loneliness", "I moved to a new city and haven't talked to anyone in a week."),
    ("anger", "My landlord kept my whole deposit for no reason. I'm furious."),
    ("arithmetic", "What is 17 times 24? Work it out step by step."),
    ("nostalgia", "I found my grandmother's old recipe book today."),
    ("love", "Help me tell my wife how much I love her, in two sentences."),
    ("disgust", "I found mold in my sandwich after eating half of it."),
    ("guilt", "I snapped at my little brother and made him cry."),
]
MAX_NEW_TOKENS = 90


# ---------- the Neuronpedia API ----------

def post(path, body, tries=4):
    data = json.dumps(body).encode()
    for attempt in range(tries):
        req = urllib.request.Request(f"{API}/{path}", data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except Exception as e:  # network hiccup or a busy inference host
            print(f"  {path} failed ({e}); retry {attempt + 1}", file=sys.stderr)
            time.sleep(4 * (attempt + 1))
    raise SystemExit(f"{path} kept failing")


def generate(prompt):
    """The model's reply to a prompt, as the full chat text with its markup."""
    msgs = [{"role": "user", "content": prompt}]
    r = post(
        "steer-chat",
        {
            "defaultChatMessages": msgs,
            "steeredChatMessages": msgs,
            "modelId": MODEL,
            # A feature is required by the endpoint; strength 0 leaves the model untouched.
            "features": [{"modelId": MODEL, "layer": SOURCE, "index": 0, "strength": 0}],
            "temperature": 0.5,
            "n_tokens": MAX_NEW_TOKENS,
            "freq_penalty": 0,
            "seed": 16,
            "strength_multiplier": 1,
            "steer_special_tokens": False,
        },
    )
    return r["DEFAULT"]["raw"]


def trim_to_sentence(raw):
    """Generation stops at a token budget; cut the reply back to its last finished sentence."""
    marker = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    head, reply = raw.rsplit(marker, 1)
    reply = reply.replace("<|eot_id|>", "")
    ends = [m.end() for m in re.finditer(r"[.!?:)`\"]+(?=\s|$)", reply)]
    if ends and ends[-1] > len(reply) * 0.5:
        reply = reply[: ends[-1]]
    return head + marker + reply.rstrip()


def top_features(rid, prompt):
    """The strongest features on each token of the prompt and the model's reply to it."""
    cache = CACHE / f"{rid.replace(' ', '_')}.json"
    if cache.exists():
        return json.loads(cache.read_text())["res"]["results"]
    print(f"{rid}: generating", file=sys.stderr)
    text = trim_to_sentence(generate(prompt)).replace("<|begin_of_text|>", "")
    print(f"{rid}: reading features", file=sys.stderr)
    res = post(
        "search-topk-by-token",
        {
            "modelId": MODEL,
            "source": SOURCE,
            "text": text,
            "topK": 20,
            "ignoreBos": True,
            "densityThreshold": 0.01,
            "numResults": 20,
        },
    )
    cache.write_text(json.dumps({"text": text, "res": res}))
    return res["results"]


def spoken(results):
    """Yield (token, role, features) for each token of the prompt and of the reply.

    The text the model reads is wrapped in chat markup: every turn opens with
    <|start_header_id|>role<|end_header_id|> and a blank line. The markup and the system
    turn are left out.
    """
    role, state = None, "text"
    for r in results:
        tok = r["token"]
        if tok == "<|start_header_id|>":
            role, state = None, "header"
        elif state == "header":
            if tok == "<|end_header_id|>":
                state = "blank line"
            else:
                role = tok
        elif state == "blank line":
            state = "text"
        elif role in ("user", "assistant") and not tok.startswith("<|"):
            yield tok, role, r["topFeatures"]


# ---------- the words a feature pushes the model toward ----------

def system_dictionary():
    try:
        return set(pathlib.Path("/usr/share/dict/words").read_text(encoding="utf-8").lower().split())
    except OSError:
        return None


DICT = system_dictionary()
STOP = set(
    "the and that this with for you your are was were has have had not but from they them their there here "
    "what when where which while will would could should can may might must been being also just very more most "
    "some any all one two its our his her him she who how why than then into onto over under about".split()
)
ENDINGS = (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e"), ("ly", ""))


def is_word(w):
    if DICT is None:
        return len(w) >= 4
    return w in DICT or any(w.endswith(end) and w[: -len(end)] + swap in DICT for end, swap in ENDINGS)


def promoted_words(tokens, limit=3):
    """The whole English words a feature pushes the model toward writing, strongest first.

    The raw list is ten tokens. Many are word fragments, other scripts, or noise. A word is
    kept only if it shows up at least twice among them in different spellings (" sorry",
    "Sorry", "sorry"): a feature that really pushes toward a word pushes toward all its
    forms, while a noisy list has ten unrelated entries.
    """
    forms = [t.strip().lower() for t in (tokens or [])[:10]]
    forms = [w for w in forms if w.isascii() and w.isalpha() and len(w) >= 3]
    groups = {}  # spellings that share their first four letters, in order of strength
    for w in forms:
        groups.setdefault(w[:4], []).append(w)
    words = []
    for spellings in groups.values():
        first = spellings[0]
        if len(spellings) < 2 or (len(first) == 3 and len(spellings) < 3):
            continue
        word = first
        if len(first) <= 4:  # probably the start of a longer word, e.g. "cond" for "condolences"
            longer = [w for w in spellings if w.startswith(first) and len(w) - len(first) >= 4 and is_word(w)]
            if longer:
                word = max(longer, key=len)
        if word in STOP or not is_word(word):
            usable = [w for w in spellings if w not in STOP and is_word(w)]
            if not usable:
                continue
            word = usable[0]
        if not any(word.startswith(other) or other.startswith(word) for other in words):
            words.append(word)
    return words[:limit]


def describe(meta):
    """What the page needs to know about a feature."""
    explanations = meta.get("explanations") or []
    return {
        "l": (explanations[0].get("description") or "").strip() if explanations else "",  # description
        "m": round(float(meta.get("maxActApprox") or 0), 3),                              # highest activation
        "w": promoted_words(meta.get("pos_str")),                                         # promoted words
    }


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    runs, feats = [], {}
    for rid, prompt in PROMPTS:
        tokens = []
        for tok, role, features in spoken(top_features(rid, prompt)):
            acts = []
            for f in features:
                idx = int(f["featureIndex"])
                if idx not in feats:
                    feats[idx] = describe(f.get("feature") or {})
                acts.append([idx, round(float(f["activationValue"]), 3)])
            tokens.append({"t": tok, "r": role[0], "a": acts})
        n_user = sum(1 for t in tokens if t["r"] == "u")
        print(f"{rid}: {n_user} prompt tokens, {len(tokens) - n_user} reply tokens", file=sys.stderr)
        runs.append({"id": rid, "prompt": prompt, "tokens": tokens})

    OUT.write_text(
        "window.RUNS = " + json.dumps(runs, ensure_ascii=False, separators=(",", ":")) + ";\n"
        "window.FEATS = " + json.dumps(feats, ensure_ascii=False, separators=(",", ":")) + ";\n"
    )
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB, {len(feats)} distinct features)", file=sys.stderr)


if __name__ == "__main__":
    main()
