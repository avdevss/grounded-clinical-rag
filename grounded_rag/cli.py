import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

from . import config
from .agent import answer_query
from .store import build_store


def cmd_query(args):
    store = build_store()
    response = answer_query(args.question, store, prompt_version=args.prompt_version, k=args.k)
    print(response.model_dump_json(indent=2))


def cmd_chunks(args):
    store = build_store()
    for chunk in store.chunks:
        print(f"{chunk.chunk_id:32} {chunk.section:28} {len(chunk.text.split()):4} words")
    print(f"{len(store.chunks)} chunks from {len({c.doc_id for c in store.chunks})} documents")


def cmd_serve(args):
    store = build_store()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/query":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                question = body["question"]
            except (ValueError, KeyError):
                self.send_error(400, "Body must be JSON with a 'question' field")
                return
            response = answer_query(question, store, prompt_version=body.get("prompt_version", "v2"))
            payload = response.model_dump_json(indent=2).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    print(f"Serving on http://localhost:{args.port}/query  (POST {{\"question\": ...}})", file=sys.stderr)
    HTTPServer(("localhost", args.port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser(prog="grounded_rag", description="Grounded clinical document QA with tool calls and schema-enforced JSON output")
    sub = parser.add_subparsers(required=True)

    query = sub.add_parser("query", help="Answer one question")
    query.add_argument("question")
    query.add_argument("--prompt-version", choices=["v1", "v2"], default="v2")
    query.add_argument("--k", type=int, default=config.TOP_K)
    query.set_defaults(func=cmd_query)

    chunks = sub.add_parser("chunks", help="Show how the corpus was chunked")
    chunks.set_defaults(func=cmd_chunks)

    serve = sub.add_parser("serve", help="Run a small HTTP API")
    serve.add_argument("--port", type=int, default=8080)
    serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
