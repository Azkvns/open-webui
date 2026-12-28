"""Small native macOS bridge: start llmster and read GGUF layer metadata. Standard library only."""

import argparse
import json
import secrets
import struct
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


class GGUFReader:
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def __init__(self, stream):
        self.stream = stream

    def unpack(self, fmt):
        size = struct.calcsize(fmt)
        data = self.stream.read(size)
        if len(data) != size:
            raise ValueError('Truncated GGUF metadata')
        return struct.unpack(fmt, data)[0]

    def string(self, read=True):
        length = self.unpack('<Q')
        if not read:
            self.stream.seek(length, 1)
            return None
        if length > 65536:
            raise ValueError('GGUF metadata string is too long')
        return self.stream.read(length).decode('utf-8')

    def skip(self, kind):
        if kind in self.sizes:
            self.stream.seek(self.sizes[kind], 1)
        elif kind == 8:
            self.string(False)
        elif kind == 9:
            subtype, count = self.unpack('<I'), self.unpack('<Q')
            if subtype in self.sizes:
                self.stream.seek(self.sizes[subtype] * count, 1)
            elif subtype == 8:
                for _ in range(count):
                    self.string(False)
            else:
                raise ValueError('Unsupported GGUF array type')
        else:
            raise ValueError('Unsupported GGUF metadata type')

    def layers(self):
        if self.stream.read(4) != b'GGUF' or self.unpack('<I') not in (2, 3):
            raise ValueError('Not a supported GGUF file')
        self.unpack('<Q')
        count = self.unpack('<Q')
        architecture = None
        blocks = {}
        for _ in range(count):
            key, kind = self.string(), self.unpack('<I')
            if key == 'general.architecture' and kind == 8:
                architecture = self.string()
            elif key.endswith('.block_count') and kind in (4, 10):
                blocks[key] = self.unpack('<I' if kind == 4 else '<Q')
            else:
                self.skip(kind)
            if architecture and f'{architecture}.block_count' in blocks:
                # llama.cpp counts the output layer in addition to the transformer blocks.
                count = blocks[f'{architecture}.block_count']
                return {'block_count': count, 'gpu_layer_count': count + 1}
        return {}


def gguf_layers(path):
    with path.open('rb') as stream:
        return GGUFReader(stream).layers()


class Launcher:
    def __init__(self, config, run=subprocess.run):
        self.config = config
        self.run = run
        self.lock = threading.Lock()

    def start(self):
        with self.lock:
            for arguments in (
                ['daemon', 'up'],
                [
                    'server',
                    'start',
                    '--bind',
                    self.config.get('runtime_bind', '0.0.0.0'),
                    '--port',
                    str(self.config.get('runtime_port', 1234)),
                ],
            ):
                self.run(
                    [self.config['lms'], *arguments],
                    check=True,
                    timeout=60,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        return {'started': True}

    def metadata(self, relative):
        root = Path(self.config['models_dir']).expanduser().resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() != '.gguf':
            raise ValueError('Model path is outside the configured model directory')
        return gguf_layers(path)


def handler_for(launcher):  # noqa: C901 - registers independent HTTP handlers
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, data):
            payload = json.dumps(data).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def authorized(self):
            supplied = self.headers.get('Authorization', '').encode()
            expected = ('Bearer ' + launcher.config['token']).encode()
            if not secrets.compare_digest(supplied, expected):
                self.reply(401, {'detail': 'Invalid launcher token'})
                return False
            return True

        def do_POST(self):
            if not self.authorized():
                return
            if self.path != '/start':
                return self.reply(404, {'detail': 'Unknown launcher operation'})
            if int(self.headers.get('Content-Length', '0')) > 2:
                return self.reply(400, {'detail': 'Start accepts no command arguments'})
            try:
                self.reply(200, launcher.start())
            except (OSError, subprocess.SubprocessError):
                self.reply(503, {'detail': 'Could not start llmster; check its installation on the Mac'})

        def do_GET(self):
            if not self.authorized():
                return
            url = urlparse(self.path)
            if url.path != '/metadata':
                return self.reply(404, {'detail': 'Unknown launcher operation'})
            try:
                path = parse_qs(url.query).get('path', [''])[0]
                self.reply(200, launcher.metadata(path))
            except (OSError, ValueError, UnicodeError, struct.error):
                self.reply(422, {'detail': 'GGUF layer metadata is unavailable'})

    return Handler


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    config = json.loads(parser.parse_args().config.read_text())
    if len(config.get('token', '')) < 32:
        parser.error('Launcher token must contain at least 32 characters')
    server = ThreadingHTTPServer(
        (config.get('bind', '0.0.0.0'), config.get('port', 1236)), handler_for(Launcher(config))
    )
    server.serve_forever()
