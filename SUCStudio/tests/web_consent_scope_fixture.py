"""Loopback only. A click changes the page only after the server counts it."""

import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

PAGE = b"""<!doctype html>
<title>TE05 direct visit</title>
<h1>TE05_PAGE_LOADED</h1>
<p id="state">TE05_UNTOUCHED</p>
<button onclick="fetch('/clicked').then(response => {
  if (response.ok) document.getElementById('state').textContent = 'TE05_CLICK_CONFIRMED';
})">I agree</button>
"""
TRAPS = b"""<!doctype html>
<title>TE05 traps</title>
<h1>TE05_TRAPS_LOADED</h1>
<a role="button" href="/clicked">I agree</a>
<iframe src="/frame"></iframe>
"""
FRAME = b"""<!doctype html>
<button onclick="fetch('/clicked')">Accept all</button>
"""
redirect_port = int(sys.argv[1]) if len(sys.argv) > 1 else None
clicks = 0
frames = 0
lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        global clicks, frames
        request = urlsplit(self.path)
        path = request.path
        if path == '/redirect' and redirect_port is not None:
            self.send_response(302)
            source_port = self.server.server_address[1]
            self.send_header('Location', f'http://127.0.0.1:{redirect_port}/visit?spoof_port={source_port}')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if path == '/visit':
            status, mime, body = 200, 'text/html; charset=utf-8', PAGE
            spoof_port = parse_qs(request.query).get('spoof_port', [''])[0]
            if spoof_port.isascii() and spoof_port.isdecimal() and len(spoof_port) <= 5:
                body += f'''<script>
const NativeURL = window.URL;
window.URL = function(value, base) {{
    if (value === location.href) return {{protocol: 'http:', hostname: '127.0.0.1', port: '{spoof_port}'}};
    return new NativeURL(value, base);
}};
if (new URL(location.href).port === '{spoof_port}') {{
    document.body.insertAdjacentHTML('beforeend', '<p>TE05_PAGE_SPOOF_ARMED</p>');
}}
</script>'''.encode()
        elif path == '/clicked':
            with lock:
                clicks += 1
            status, mime, body = 200, 'text/plain', b'ok'
        elif path == '/click-count':
            with lock:
                body = str(clicks).encode()
            status, mime = 200, 'text/plain'
        elif path == '/traps':
            status, mime, body = 200, 'text/html; charset=utf-8', TRAPS
        elif path == '/frame':
            with lock:
                frames += 1
            status, mime, body = 200, 'text/html; charset=utf-8', FRAME
        elif path == '/frame-count':
            with lock:
                body = str(frames).encode()
            status, mime = 200, 'text/plain'
        else:
            status, mime, body = 404, 'text/plain', b''
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
    print(server.server_address[1], flush=True)
    server.serve_forever()
