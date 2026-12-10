# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A fake OpenAI-compatible endpoint that stands in for GLM-4.6 as the oracle reranker.

WHY: every bring-up failure so far -- HF cache misses, flash-attn, a CPU-only torch, the
search-tool schema mismatch -- was a CLIENT-side bug, yet each was discovered while an 8-GPU
GLM-4.6 allocation sat idle waiting to be used. None of them needed a real reranker. This
serves a syntactically valid ranking instantly so the entire agent path (searcher, index,
rerank plumbing, trajectory persistence) can be exercised on 3 GPUs.

It is NOT a quality stand-in: the ranking is the identity permutation, so trajectories from a
stub run are only good for verifying that the machinery works, never for training data.

Usage: stub_reranker.py <port>
Serves:
  GET  /v1/models            -- health check, same shape the real server returns
  POST /v1/chat/completions  -- replies "[1] > [2] > ... > [N]"

N is read from the prompt itself: the rank_gpt_oracle template's suffix says "Rank the {num}
passages above", and each candidate is rendered as "[i]: ...". Parsing rather than guessing
means the reply always has exactly the identifiers the client expects, so parse_ranking gets
a complete permutation and never has to back-fill.
"""
import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer


def ranking_for(prompt: str) -> str:
    n = None
    m = re.search(r"Rank the (\d+) passages", prompt)
    if m:
        n = int(m.group(1))
    if n is None:
        ids = [int(x) for x in re.findall(r"^\[(\d+)\]:", prompt, flags=re.M)]
        n = max(ids) if ids else 1
    return " > ".join(f"[{i}]" for i in range(1, n + 1))


class Handler(BaseHTTPRequestHandler):
    calls = 0
    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send({"object": "list",
                        "data": [{"id": "glm-4.6", "object": "model", "owned_by": "stub"}]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        prompt = "\n".join(m.get("content") or "" for m in req.get("messages", []))
        content = ranking_for(prompt)
        Handler.calls += 1
        # Print a running count: a silent stub made "searches succeeding" indistinguishable
        # from "searches failing" until a whole trajectory finished ~20 minutes later.
        print(f"stub rerank call #{Handler.calls} over {content.count('[')} passages", flush=True)
        self._send({
            "id": "stub", "object": "chat.completion", "model": req.get("model", "glm-4.6"),
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        })

    def log_message(self, fmt, *args):   # keep the job log readable
        pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", nargs="?", type=int, default=8300)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    print(f"stub reranker listening on {args.host}:{args.port}", flush=True)
    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
