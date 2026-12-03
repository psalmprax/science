"""Smoke test of the language models that NVIDIA's hosted API (the NVIDIA_API_KEY of this repository's CI) can call,
for study 31 of psalmprax/non-neural-program-search: which model to use as the language-model baseline. Development
tasks only (tasks.json; no task of the study's test set). Standard library only; the key is read from the environment
and never printed.

    python smoke.py models <out.json>                 the chat models the key lists, and which candidates are among them
    python smoke.py run <model> <tasks.json> <out.json>

Each task: the training examples and the held-out inputs in one prompt (study 31's registered prompt, at most 40
inputs a request), temperature 0, one answer; right = every held-out output exactly equal.
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

BASE = "https://integrate.api.nvidia.com/v1"
CANDIDATES = ["openai/gpt-oss-120b", "nvidia/nemotron-3-ultra-550b-a55b", "mistralai/mistral-large-4-1t-a52b", "moonshotai/kimi-k3.1-pro",
              "z-ai/glm-5.3-flash", "minimaxai/minimax-m3.1-flash", "deepseek-ai/deepseek-v3.1", "qwen/qwen3-coder-480b-a35b-instruct"]
CHUNK = 40
PROMPT = """You are given examples of a text transformation. Each example has one or more input strings and one output string.

Examples:
{examples}

Apply the same transformation to each of the following inputs. Answer with a JSON list of {n} strings, one output per input, in the same order, and nothing else.

Inputs:
{inputs}
"""
THINK = re.compile(r"<think>.*?</think>", re.S)


def call(path, payload=None, timeout=240):
    key = os.environ.get("NVIDIA_API_KEY", "")
    if not key:
        raise SystemExit("NVIDIA_API_KEY is not set")
    req = urllib.request.Request(BASE + path, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "Accept": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as f:
                return json.load(f)
        except urllib.error.HTTPError as e:
            body = e.read()[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(15 * (attempt + 1))
                continue
            return {"error": f"HTTP {e.code}: {body!r}"}
        except Exception as e:
            if attempt < 3:
                time.sleep(15 * (attempt + 1))
                continue
            return {"error": repr(e)[:300]}


def text_of(r):
    try:
        m = r["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return ""
    c = m.get("content") or ""
    if isinstance(c, list):
        c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return THINK.sub("", c)


def parse(text, n):
    for m in reversed(list(re.finditer(r"\[[^\[\]]*\]", text or "", re.S))):
        try:
            v = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(v, list) and len(v) == n:
            return [str(x) for x in v]
    return None


def models(out):
    r = call("/models", timeout=60)
    listed = sorted(m["id"] for m in r.get("data", [])) if "data" in r else []
    json.dump({"listed": listed, "candidates": [c for c in CANDIDATES if c in listed], "error": r.get("error")}, open(out, "w"), indent=1)
    print(json.dumps({"candidates": [c for c in CANDIDATES if c in listed], "n_listed": len(listed)}))


def run(model, tasks_path, out):
    tasks = json.load(open(tasks_path))["tasks"]
    rows = []
    for t in tasks:
        ex = "\n".join(f"Input: {json.dumps(i, ensure_ascii=False)}  Output: {json.dumps(o, ensure_ascii=False)}" for i, o in zip(t["train_in"], t["train_out"]))
        answer, usage, errors, t0 = [], [], [], time.time()
        for a in range(0, len(t["test_in"]), CHUNK):
            part = t["test_in"][a:a + CHUNK]
            prompt = PROMPT.format(examples=ex, n=len(part), inputs="\n".join(json.dumps(i, ensure_ascii=False) for i in part))
            r = call("/chat/completions", {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                                           "max_tokens": 6000 + 48 * len(part)})
            got = parse(text_of(r), len(part))
            answer = None if answer is None or got is None else answer + got
            usage.append(r.get("usage")); errors.append(r.get("error"))
            time.sleep(1.6)
        right = answer is not None and answer == t["test_out"]
        share = 0.0 if answer is None else sum(x == y for x, y in zip(answer, t["test_out"])) / len(t["test_out"])
        rows.append({"name": t["name"], "right": right, "share": round(share, 3), "parsed": answer is not None, "seconds": round(time.time() - t0, 1),
                     "usage": usage, "error": [e for e in errors if e]})
        print(model, t["name"], "right" if right else ("wrong" if answer is not None else "unparsed"), rows[-1]["seconds"], flush=True)
    summary = {"model": model, "tasks": len(rows), "right": sum(r["right"] for r in rows), "parsed": sum(r["parsed"] for r in rows),
               "mean share": round(sum(r["share"] for r in rows) / len(rows), 3), "mean seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1),
               "errors": sum(1 for r in rows if r["error"])}
    json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    if sys.argv[1] == "models":
        models(sys.argv[2])
    else:
        run(sys.argv[2], sys.argv[3], sys.argv[4])
