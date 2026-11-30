"""Offline localhost UI and API. Start a single process for one ordered stream."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import argparse
import json
from service import SparkovService,InputError,strict_json
HERE=Path(__file__).resolve().parent

def make_server(port=8765):
    service=SparkovService()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass  # Transaction bodies and card grouping keys never enter request logs.
        def send(self,status,body,kind="application/json; charset=utf-8"):
            data=json.dumps(body,allow_nan=False).encode() if isinstance(body,dict) else body
            self.send_response(status)
            self.send_header("Content-Type",kind)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            if self.path=="/":
                self.send(200,(HERE/"index.html").read_bytes(),"text/html; charset=utf-8")
            elif self.path=="/api/status":
                with service.lock:
                    self.send(200,dict(model="sparkov_v2_sampled_regularized",threshold=service.config["threshold"],
                        stream_watermark=service.state["watermark"],scored_transactions=len(service.transactions),
                        maximum_batch=service.config["maximum_batch"],notice="One shared, in-memory offline stream."))
            else:self.send(404,dict(error="Route not found."))
        def do_POST(self):
            # Cross-origin browser requests are rejected; this is an offline local trial.
            origin=self.headers.get("Origin")
            expected="http://"+self.headers.get("Host","")
            if origin and origin!=expected:
                self.send(403,dict(error="Cross-origin requests are unsupported."));return
            if self.path!="/api/sparkov/predict":
                self.send(404,dict(error="Route not found."));return
            if self.headers.get("Content-Type","").split(";")[0].strip()!="application/json":
                self.send(415,dict(error="Use application/json."));return
            try:
                if self.headers.get("Transfer-Encoding"):
                    raise InputError("Transfer encoding is unsupported.")
                size=int(self.headers.get("Content-Length","0"))
                if not 1<=size<=service.config["maximum_request_bytes"]:
                    raise InputError("Request is empty or exceeds the 128 KiB limit.",413)
                body=self.rfile.read(size)
                if len(body)!=size:raise InputError("Incomplete request body.")
                payload=strict_json(body.decode("utf-8"))
                answer=service.predict(payload)
                self.send(200,answer)
            except InputError as error:
                self.send(error.status,dict(error=str(error)))
            except (ValueError,UnicodeDecodeError):
                self.send(400,dict(error="Invalid request encoding or length."))
            except Exception:
                self.send(500,dict(error="Inference failed; no prediction was committed."))
    server=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    server.sparkov_service=service
    return server

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8765)
    args=parser.parse_args()
    server=make_server(args.port)
    print(f"Offline Sparkov trial at http://127.0.0.1:{server.server_port}",flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
