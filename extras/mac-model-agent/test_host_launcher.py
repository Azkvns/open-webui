import io
import json
import plistlib
import runpy
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import httpx
import install as installer
from host_launcher import Launcher, gguf_layers, handler_for


def gguf_string(value):
    encoded = value.encode()
    return struct.pack('<Q', len(encoded)) + encoded


def write_gguf(path):
    fields = [
        gguf_string('general.architecture') + struct.pack('<I', 8) + gguf_string('llama'),
        gguf_string('tokenizer.ggml.tokens') + struct.pack('<IIQ', 9, 8, 2) + gguf_string('a') + gguf_string('b'),
        gguf_string('llama.block_count') + struct.pack('<II', 4, 32),
    ]
    path.write_bytes(b'GGUF' + struct.pack('<IQQ', 3, 0, len(fields)) + b''.join(fields))


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.commands = []
        self.launcher = Launcher(
            {'token': 'a' * 40, 'lms': '/Mac Path/lms', 'models_dir': str(self.root)},
            run=lambda arguments, **options: self.commands.append((arguments, options)),
        )
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(self.launcher))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.client = httpx.Client(base_url=f'http://127.0.0.1:{self.server.server_port}', trust_env=False)
        self.headers = {'Authorization': 'Bearer ' + self.launcher.config['token']}

    def tearDown(self):
        self.client.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.directory.cleanup()

    def test_no_native_process_is_started_without_authentication(self):
        self.assertEqual(self.client.post('/start', json={}).status_code, 401)
        self.assertFalse(self.commands)

    def test_authenticated_start_runs_only_fixed_native_commands(self):
        response = self.client.post('/start', json={}, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.commands[0][0], ['/Mac Path/lms', 'daemon', 'up'])
        self.assertEqual(
            self.commands[1][0], ['/Mac Path/lms', 'server', 'start', '--bind', '0.0.0.0', '--port', '1234']
        )
        self.assertFalse(self.commands[0][1].get('shell', False))

    def test_request_cannot_supply_a_shell_command(self):
        response = self.client.post('/start', json={'command': 'not permitted'}, headers=self.headers)
        self.assertEqual(response.status_code, 400)
        self.assertFalse(self.commands)

    def test_native_start_failure_is_reported(self):
        def fail(*_, **__):
            raise subprocess.CalledProcessError(1, 'lms')

        self.launcher.run = fail
        self.assertEqual(self.client.post('/start', json={}, headers=self.headers).status_code, 503)

    def test_reads_gpu_layer_count_without_loading_weights(self):
        model = self.root / 'model.gguf'
        write_gguf(model)
        self.assertEqual(gguf_layers(model), {'block_count': 32, 'gpu_layer_count': 33})
        response = self.client.get('/metadata', params={'path': 'model.gguf'}, headers=self.headers)
        self.assertEqual(response.json()['gpu_layer_count'], 33)
        self.assertFalse(self.commands)

    def test_metadata_cannot_read_outside_the_model_directory(self):
        response = self.client.get('/metadata', params={'path': '../private.gguf'}, headers=self.headers)
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get('/metadata', params={'path': 'model.gguf'}).status_code, 401)


class LauncherInstallationTests(unittest.TestCase):
    def test_installs_only_launcher_and_pairs_the_container(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            lms = home / 'lms'
            lms.touch()
            args = ['install.py', '--launcher', '--lms', str(lms), '--bind', '0.0.0.0']
            with (
                patch.object(installer.sys, 'platform', 'darwin'),
                patch.object(installer.Path, 'home', return_value=home),
                patch.object(installer.sys, 'argv', args),
                patch.object(installer.subprocess, 'run') as command,
                redirect_stdout(io.StringIO()) as output,
            ):
                installer.main()
                target = home / 'Library/Application Support/OpenWebUIModelAgent'
                config_path = target / 'launcher.json'
                config = json.loads(config_path.read_text())
                self.assertEqual(config_path.stat().st_mode & 0o777, 0o600)
                self.assertNotIn(config['token'], output.getvalue())
                self.assertFalse((target / 'venv').exists())
                self.assertTrue(all(call.args[0][0] == 'launchctl' for call in command.call_args_list))
                plist_path = home / 'Library/LaunchAgents/local.openwebui.llmster-launcher.plist'
                plist = plistlib.loads(plist_path.read_bytes())
                self.assertIn(str(target / 'host_launcher.py'), plist['ProgramArguments'])
                installer.main()
                self.assertEqual(json.loads(config_path.read_text())['token'], config['token'])
                script = home / 'configure-docker.py'
                shutil.copyfile(Path(__file__).with_name('configure-docker.py'), script)
                with patch('sys.argv', [str(script), '--launcher-config', str(config_path)]):
                    runpy.run_path(str(script), run_name='__main__')
                docker = json.loads((home / 'docker-config/config.json').read_text())
                self.assertEqual(docker['launcher_token'], config['token'])
                self.assertEqual(docker['launcher_url'], 'http://host.docker.internal:1236')


if __name__ == '__main__':
    unittest.main()
