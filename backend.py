import json
import math
import os
import platform
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HOST = "127.0.0.1"
PORT = 8000


def eval_neuron(node: dict, incoming_count: int) -> tuple[float, dict]:
    w = float(node.get("w", 1.0))
    b = float(node.get("b", 0.0))
    t = float(node.get("t", 1.0))
    act = str(node.get("activation", "ReLU"))

    x_input = 1.0 + incoming_count * 0.5
    z = w * x_input + b

    if act == "ReLU":
        y = max(0.0, z)
        deriv = 1.0 if z > 0 else 0.0
    elif act == "Sigmoid":
        clamped = max(-40.0, min(40.0, z))
        y = 1.0 / (1.0 + math.exp(-clamped))
        deriv = y * (1.0 - y)
    elif act == "Tanh":
        y = math.tanh(z)
        deriv = 1.0 - y * y
    else:
        y = z
        deriv = 1.0

    err = y - t
    mse = err * err
    grad = 2.0 * err * deriv * x_input
    return y, {"z": round(z, 4), "y": round(y, 4), "mse": round(mse, 5), "grad": round(grad, 4)}


def shift_alpha(text: str, shift: int) -> str:
    k = ((shift % 26) + 26) % 26
    out = []
    for ch in text:
        code = ord(ch)
        if 65 <= code <= 90:
            out.append(chr(((code - 65 + k) % 26) + 65))
        elif 97 <= code <= 122:
            out.append(chr(((code - 97 + k) % 26) + 97))
        else:
            out.append(ch)
    return "".join(out)


def eval_tokenizer(node: dict) -> tuple[float, dict]:
    mode = node.get("tokenizerMode", "encrypt")
    shift = int(node.get("shiftKey", 3))
    lib = node.get("library") or {}
    raw_text = str(node.get("sampleText", "")).strip()
    parts = raw_text.split() if raw_text else []
    reverse_lib = {str(v): k for k, v in lib.items()}

    if mode == "decrypt":
        tokens = []
        for piece in parts:
            if piece.startswith("#"):
                body = piece[1:]
                id_part, _, shifted_part = body.partition(":")
                if id_part in reverse_lib:
                    tokens.append(reverse_lib[id_part])
                elif shifted_part:
                    tokens.append(shift_alpha(shifted_part, -shift))
                else:
                    tokens.append(f"[#{id_part}]")
            else:
                tokens.append(shift_alpha(piece, -shift))
    else:
        tokens = []
        for word in parts:
            lower = word.lower()
            shifted = shift_alpha(word, shift)
            if lower in lib:
                tokens.append(f"#{lib[lower]}:{shifted}")
            else:
                tokens.append(shifted)

    output_text = " ".join(tokens)
    signal = float(len(tokens)) if len(tokens) > 0 else 1.0
    return signal, {"tokenCount": len(tokens), "outputText": output_text}


def eval_condition(node: dict, incoming_signal) -> tuple[float, dict]:
    op = node.get("condOp", ">=")
    raw_thresh = str(node.get("condThresh", "0.5")).strip()
    if op == "contains":
        passed = raw_thresh.lower() in str(incoming_signal).lower()
        return (1.0 if passed else 0.0), {"passed": passed, "inputVal": incoming_signal}

    try:
        sig_num = float(incoming_signal)
    except (TypeError, ValueError):
        sig_num = 0.0
    try:
        thresh_num = float(raw_thresh)
    except (TypeError, ValueError):
        thresh_num = 0.5

    ops = {
        ">=": sig_num >= thresh_num,
        ">": sig_num > thresh_num,
        "<": sig_num < thresh_num,
        "==": sig_num == thresh_num,
    }
    passed = ops.get(op, sig_num >= thresh_num)
    return (1.0 if passed else 0.0), {"passed": passed, "inputVal": round(sig_num, 4)}


def count_by_kind(nodes: list[dict], edges: list[dict]) -> dict:
    counts = {"neuron": 0, "tokenizer": 0, "condition": 0, "ai": 0, "print": 0, "other": 0}
    for n in nodes:
        k = n.get("kind", "neuron")
        if k in counts:
            counts[k] += 1
        else:
            counts["other"] += 1
    counts["totalNodes"] = len(nodes)
    counts["totalEdges"] = len(edges)
    return counts


def run_graph_flow(nodes: list[dict], edges: list[dict], libraries: list[str]) -> dict:
    start_ts = time.perf_counter()
    incoming_map = {n["uid"]: 0 for n in nodes if "uid" in n}
    for e in edges:
        dst = e.get("toUid")
        if dst in incoming_map:
            incoming_map[dst] += 1

    node_signals = {}
    node_results = {}
    prints = []
    trace = []
    current_signal = 1.0

    for n in nodes:
        uid = n.get("uid", "")
        cid = n.get("customId", uid)
        kind = n.get("kind", "neuron")
        in_deg = incoming_map.get(uid, 0)

        pred_vals = [node_signals[e["fromUid"]] for e in edges if e.get("toUid") == uid and e.get("fromUid") in node_signals]
        sig_in = sum(pred_vals) / len(pred_vals) if pred_vals else current_signal

        if kind == "tokenizer":
            sig_out, details = eval_tokenizer(n)
            trace.append(f"[PY Tokenizer:{cid}] -> {details['outputText'] or '(empty)'}")
        elif kind == "condition":
            sig_out, details = eval_condition(n, sig_in)
            trace.append(f"[PY Condition:{cid}] => {'TRUE' if details['passed'] else 'FALSE'}")
        elif kind == "print":
            prefix = str(n.get("printPrefix", "")).strip()
            formatted = f"{prefix}: {sig_in}" if prefix else f"{cid} -> {sig_in}"
            prints.append(formatted)
            sig_out = sig_in
            details = {"printed": formatted}
            trace.append(f"[PY Print:{cid}] {formatted}")
        elif kind == "ai":
            model = n.get("aiModel", "gemini-2.5-flash")
            temp = float(n.get("aiTemp", 0.7))
            prompt = str(n.get("aiPrompt", "Process connected AI signals")).strip() or "Process connected AI signals"
            has_key = bool(str(n.get("apiKey", "")).strip())
            key_note = "API key provided" if has_key else "no key sent"
            out_msg = f"[{model} | temp={temp:.2f} | {key_note}] {prompt} (sig={float(sig_in):.2f})"
            details = {"outputText": out_msg}
            sig_out = sig_in
            trace.append(f"[PY AI:{cid}] {out_msg}")
        else:
            sig_out, details = eval_neuron(n, in_deg)
            trace.append(f"[PY Neuron:{cid}] act={n.get('activation', 'ReLU')} y={details['y']} mse={details['mse']}")

        node_signals[uid] = sig_out
        node_results[uid] = details
        current_signal = sig_out

    elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
    return {
        "status": "ok",
        "elapsedMs": elapsed_ms,
        "counts": count_by_kind(nodes, edges),
        "libraries": libraries,
        "prints": prints,
        "trace": trace,
        "nodeResults": node_results,
    }


def get_host_performance() -> dict:
    cpu_count = os.cpu_count() or 1
    load_1m = None
    if hasattr(os, "getloadavg"):
        try:
            load_1m = round(os.getloadavg()[0], 2)
        except OSError:
            load_1m = None

    return {
        "os": platform.system(),
        "osRelease": platform.release(),
        "machine": platform.machine(),
        "pythonVersion": platform.python_version(),
        "cpuCount": cpu_count,
        "loadAvg1m": load_1m,
    }


def generate_python_script(nodes: list[dict], edges: list[dict], libraries: list[str]) -> str:
    lines = [
        "# Generated by Visual AI Scratch Backend",
        "",
    ]
    if libraries:
        lines.append(f"# Configured packages: {', '.join(libraries)}")
    lines.extend([
        "",
        "class AIGraphRunner:",
        "    def __init__(self):",
        "        self.nodes = {",
    ])
    for n in nodes:
        cid = str(n.get("customId", "node")).replace('"', '\\"')
        kind = str(n.get("kind", "neuron")).replace('"', '\\"')
        lines.append(f'            "{cid}": {{"kind": "{kind}"}},')
    lines.extend([
        "        }",
        "        self.edges = [",
    ])
    for e in edges:
        lines.append(f'            ("{e.get("fromUid")}", "{e.get("toUid")}"),')
    lines.extend([
        "        ]",
        "",
        "    def summary(self):",
        '        return {"node_count": len(self.nodes), "edge_count": len(self.edges)}',
        "",
        'if __name__ == "__main__":',
        "    runner = AIGraphRunner()",
        "    print(runner.summary())",
    ])
    return "\n".join(lines)


class PlaygroundHandler(BaseHTTPRequestHandler):
    def _set_headers(self, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def do_OPTIONS(self):
        self._set_headers(204)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            self._set_headers(200)
            self.wfile.write(json.dumps({"status": "ok", "service": "ai-scratch-backend"}).encode("utf-8"))
        elif path == "/api/performance":
            self._set_headers(200)
            self.wfile.write(json.dumps({"status": "ok", "host": get_host_performance()}).encode("utf-8"))
        else:
            self._set_headers(404)
            self.wfile.write(json.dumps({"error": "Not found"}).encode("utf-8"))

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            payload = self._read_json()
        except json.JSONDecodeError:
            self._set_headers(400)
            self.wfile.write(json.dumps({"error": "Invalid JSON"}).encode("utf-8"))
            return

        nodes = payload.get("nodes") or []
        edges = payload.get("edges") or []
        libraries = payload.get("libraries") or []

        if path == "/api/nodes/counts":
            self._set_headers(200)
            self.wfile.write(json.dumps({"status": "ok", "counts": count_by_kind(nodes, edges)}).encode("utf-8"))
        elif path == "/api/flow/run":
            self._set_headers(200)
            self.wfile.write(json.dumps(run_graph_flow(nodes, edges, libraries)).encode("utf-8"))
        elif path == "/api/codegen":
            self._set_headers(200)
            self.wfile.write(json.dumps({"status": "ok", "script": generate_python_script(nodes, edges, libraries)}).encode("utf-8"))
        else:
            self._set_headers(404)
            self.wfile.write(json.dumps({"error": "Endpoint not found"}).encode("utf-8"))

    def log_message(self, format, *args):
        return


def main():
    server = ThreadingHTTPServer((HOST, PORT), PlaygroundHandler)
    print(f"AI Scratch Backend running at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down backend.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
