#!/usr/bin/env python3
"""Multi-threaded Python HTTP server with HTTP Byte-Range (206 Partial Content) support.

Enables instant Chrome/Safari `<audio>` seeking and multi-track playback for Duplex-World-Bench.
"""

from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re


RANGE_RE = re.compile(r"bytes=(\d+)-(\d*)")


class RangeHTTPRequestHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().send_head()
        if not os.path.exists(path):
            self.send_error(404, "File not found")
            return None

        range_hdr = self.headers.get("Range")
        if not range_hdr:
            f = open(path, "rb")
            fs = os.fstat(f.fileno())
            self.send_response(200)
            self.send_header("Content-type", self.guess_type(path))
            self.send_header("Content-Length", str(fs.st_size))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self._range_slice = None
            return f

        m = RANGE_RE.match(range_hdr.strip())
        if not m:
            return super().send_head()

        f = open(path, "rb")
        file_size = os.fstat(f.fileno()).st_size
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else file_size - 1
        end = min(end, file_size - 1)
        if start >= file_size or start > end:
            f.close()
            self.send_error(416, "Requested Range Not Satisfiable")
            return None

        length = end - start + 1
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-type", self.guess_type(path))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        self._range_slice = length
        return f

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_range_slice", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        buf_size = 64 * 1024
        while remaining > 0:
            chunk = source.read(min(buf_size, remaining))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve Duplex-World-Bench HTML viewer with Byte-Range support")
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18766)
    args = ap.parse_args()

    os.chdir(args.dir)
    server = ThreadingHTTPServer((args.host, args.port), RangeHTTPRequestHandler)
    print(f"[Bench Viewer Server] Serving {args.dir} on http://{args.host}:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
