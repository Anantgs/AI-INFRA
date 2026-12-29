import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from model import load_model, predict

MODEL = load_model()


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, data):
        body = json.dumps(data, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.respond(200, {"status": "ok", "services": sorted(MODEL["services"])})
        else:
            self.respond(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/predict":
            return self.respond(404, {"error": "Not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Request body must be between 1 and 4096 bytes")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Request body must be a JSON object")
            self.respond(200, predict(MODEL, data.get("service"), data.get("cost_usd")))
        except (ValueError, UnicodeDecodeError) as error:
            self.respond(400, {"error": str(error)})


if __name__ == "__main__":
    print("Listening at http://127.0.0.1:8000", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
