#!/usr/bin/env python3
"""Failure-path test: a judge that answers ok but leaves out the last lesion (and kills the first)."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        les = [dict(label=x["label"], scores=[9.0, 9.0, 9.0, 9.0], votes=4, kill=True, png="", title={})
               for x in req["lesions"][:-1]]
        b = json.dumps(dict(ok=True, lesions=les)).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


ThreadingHTTPServer(("127.0.0.1", 5009), H).serve_forever()
