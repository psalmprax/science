"""Study 31's language-model arm for psalmprax/non-neural-program-search (amendment 1): one model through NVIDIA's
hosted API on PROSE's Transformation.Text tasks, one shard of them. The tasks are fetched from Microsoft's repository
by the workflow; this script checks their hashes, applies the registered protocol (prose31.py, copied unchanged), asks
the model, and scores each answer here. It prints, per task, only the name and the scores: no task text and no answer
(this repository is public and the benchmark asks not to redistribute its data). Standard library only.

    python run.py <prose Transformation.Text dir> <model> <shard> <of>
"""
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prose31  # noqa: E402

BASE = "https://integrate.api.nvidia.com/v1"
LIST_SHA = "59ccebcd2fcfbb124204275f3e63575eb690e8a5cbeb989d64f767d81145e409"
CHUNK = 40
PROMPT = """You are given examples of a text transformation. Each example has one or more input strings and one output string.

Examples:
{examples}

Apply the same transformation to each of the following inputs. Answer with a JSON list of {n} strings, one output per input, in the same order, and nothing else.

Inputs:
{inputs}
"""
THINK = re.compile(r"<think>.*?</think>", re.S)


def call(payload, timeout=300):
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Authorization": "Bearer " + os.environ["NVIDIA_API_KEY"], "Content-Type": "application/json",
                                          "Accept": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as f:
                return json.load(f)
        except urllib.error.HTTPError as e:
            code = e.code
            if code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(20 * (attempt + 1))
                continue
            return {"error": f"HTTP {code}"}
        except Exception as e:
            if attempt < 3:
                time.sleep(20 * (attempt + 1))
                continue
            return {"error": type(e).__name__}


def text_of(r):
    try:
        c = r["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""
    if isinstance(c, list):
        c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return THINK.sub("", c)


def parse(text, n):
    """the first JSON list of n items among: the whole reply, its first '[' to its last ']', each bracketed span from
    the last one back"""
    cands = [text.strip()]
    a, b = text.find("["), text.rfind("]")
    if 0 <= a < b:
        cands.append(text[a:b + 1])
    cands += [m.group(0) for m in reversed(list(re.finditer(r"\[[^\[\]]*\]", text, re.S)))]
    for c in cands:
        try:
            v = json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(v, list) and len(v) == n:
            return [x if isinstance(x, str) else json.dumps(x) if not isinstance(x, (int, float)) else str(x) for x in v]
    return None


def main():
    root, model, k, of = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    prose31.ROOT = root
    _, files = prose31.manifest()
    whole = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if whole != LIST_SHA:
        raise SystemExit(f"the tasks' hashes differ from the registered ones: {whole}")
    tasks = prose31.load()
    for i, t in enumerate(tasks):
        if i % of != k or not t["test_out"]:
            continue
        ex = "\n".join(f"Input: {json.dumps(x, ensure_ascii=False)}  Output: {json.dumps(o, ensure_ascii=False)}" for x, o in zip(t["train_in"], t["train_out"]))
        answer, tokens, errors, t0 = [], 0, 0, time.time()
        for a in range(0, len(t["test_in"]), CHUNK):
            part = t["test_in"][a:a + CHUNK]
            prompt = PROMPT.format(examples=ex, n=len(part), inputs="\n".join(json.dumps(x, ensure_ascii=False) for x in part))
            r = call({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 6000 + 48 * len(part)})
            got = parse(text_of(r), len(part))
            answer = None if answer is None or got is None else answer + got
            tokens += int((r.get("usage") or {}).get("total_tokens") or 0)
            errors += "error" in r
            time.sleep(1.6)
        right = answer is not None and answer == t["test_out"]
        share = 0.0 if answer is None else sum(x == y for x, y in zip(answer, t["test_out"])) / len(t["test_out"])
        row = {"name": t["name"], "right": right, "share": round(share, 4), "parsed": answer is not None, "tokens": tokens,
               "errors": errors, "seconds": round(time.time() - t0, 1)}
        print("NNPS31_ROW " + json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
