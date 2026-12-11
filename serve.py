#!/usr/bin/env python3
"""Static server for dist/: clean URLs, the designed 404 page with a real 404 status, gzip for text,
long caching for versioned assets.   python3 serve.py [--port 8080] [--bind 0.0.0.0]"""
import argparse
import gzip
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dist')
TEXT = ('text/', 'application/javascript', 'application/json', 'image/svg+xml', 'application/xml')
mimetypes.add_type('font/woff2', '.woff2')
mimetypes.add_type('text/javascript', '.js')
_gz = {}


def resolve(url_path):
    rel = os.path.normpath(unquote(url_path)).lstrip('/')
    full = os.path.realpath(os.path.join(ROOT, rel))
    if full != ROOT and not full.startswith(ROOT + os.sep):
        return None
    if os.path.isdir(full):
        full = os.path.join(full, 'index.html')
    return full if os.path.isfile(full) else None


class Handler(BaseHTTPRequestHandler):
    server_version = 'pww'
    protocol_version = 'HTTP/1.1'

    def do_GET(self):
        self.reply(body=True)

    def do_HEAD(self):
        self.reply(body=False)

    def reply(self, body):
        parts = urlsplit(self.path)
        full, status = resolve(parts.path), 200
        if full is None:
            full, status = os.path.join(ROOT, '404.html'), 404
        if not os.path.isfile(full):
            self.send_error(404)
            return
        ctype = mimetypes.guess_type(full)[0] or 'application/octet-stream'
        with open(full, 'rb') as f:
            data = f.read()
        headers = {'Content-Type': ctype + ('; charset=utf-8' if ctype.startswith(TEXT) else '')}
        if ctype.startswith(TEXT) and 'gzip' in self.headers.get('Accept-Encoding', ''):
            mtime = os.path.getmtime(full)   # one entry per file: a rebuild replaces it, so the cache cannot grow
            if _gz.get(full, (None,))[0] != mtime:
                _gz[full] = (mtime, gzip.compress(data, 6))
            data = _gz[full][1]
            headers['Content-Encoding'] = 'gzip'
            headers['Vary'] = 'Accept-Encoding'
        versioned = 'v=' in parts.query or full.endswith('.woff2')
        headers['Cache-Control'] = 'public, max-age=31536000, immutable' if versioned and status == 200 else 'no-cache'
        headers['X-Content-Type-Options'] = 'nosniff'
        headers['Content-Length'] = str(len(data))
        self.send_response(status)
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--bind', default='0.0.0.0')
    ap.add_argument('--dir', default='dist', help='folder to serve, relative to this file')
    a = ap.parse_args()
    ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), a.dir)
    ThreadingHTTPServer((a.bind, a.port), Handler).serve_forever()
