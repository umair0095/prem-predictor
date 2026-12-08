"""Minimal static file server for the web/ folder.

Why not `python3 -m http.server`? That CLI evaluates os.getcwd() while parsing
its --directory flag, which fails in sandboxed launch environments. Here we
chdir to an absolute path first, sidestepping the problem entirely.

    python3 web/serve.py           # serves web/ on http://localhost:5173
"""
import http.server
import os
import socketserver

PORT = int(os.environ.get("PORT", "5173"))
WEB_DIR = os.path.dirname(os.path.abspath(__file__))

os.chdir(WEB_DIR)

Handler = http.server.SimpleHTTPRequestHandler
Handler.extensions_map.setdefault(".json", "application/json")

with socketserver.TCPServer(("", PORT), Handler) as httpd:
    print(f"Serving {WEB_DIR} at http://localhost:{PORT}")
    httpd.serve_forever()
