import asyncio
import copy
import io
import json
import plistlib
import runpy
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx
import install as installer
from fastapi import HTTPException
from mac_agent import Manager, Settings, create_app, gpu_setting, schema, validate_values


class Runtime:
    def __init__(self):
        self.models = [
            dict(type='llm', key=key, format=fmt, max_context_length=32768, loaded_instances=[])
            for key, fmt in [('gguf', 'gguf'), ('mlx', 'mlx')]
        ]
        self.calls = []
        self.counter = 0
        self.generation_started = asyncio.Event()
        self.generation_finish = asyncio.Event()
        self.block_generation = False
        self.fail_generation = False

    async def handle(self, request):
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        self.calls.append((path, body))
        if path == '/api/v1/models':
            return httpx.Response(200, json={'models': copy.deepcopy(self.models)})
        if path == '/api/v1/models/load':
            model = next(item for item in self.models if item['key'] == body['model'])
            self.counter += 1
            instance = f'instance-{self.counter}'
            config = {key: value for key, value in body.items() if key not in ('model', 'echo_load_config')}
            model['loaded_instances'] = [dict(id=instance, config=config)]
            return httpx.Response(200, json=dict(instance_id=instance, load_config=config, status='loaded'))
        if path == '/api/v1/models/unload':
            for model in self.models:
                model['loaded_instances'] = [
                    item for item in model['loaded_instances'] if item['id'] != body['instance_id']
                ]
            return httpx.Response(200, json={'ok': True})
        if path == '/v1/chat/completions':
            self.generation_started.set()
            if self.block_generation:
                await self.generation_finish.wait()
            if self.fail_generation:
                return httpx.Response(500, json={'error': 'upstream failure'})
            if body.get('stream'):
                return httpx.Response(
                    200, text='data: {"choices":[]}\n\ndata: [DONE]\n\n', headers={'content-type': 'text/event-stream'}
                )
            return httpx.Response(200, json={'choices': [{'message': {'content': 'ok'}}]})
        return httpx.Response(404)


class FakeSDK:
    def __init__(self, runtime):
        self.runtime = runtime
        self.inference = {'temperature': 0.37, 'top_p': 0.83, 'top_k': 17, 'max_tokens': -1, 'reasoning_effort': False}
        self.error = False
        self.loads = []

    async def load(self, key, config, baseline):
        self.loads.append((key, dict(config), dict(baseline)))
        names = {
            'contextLength': 'context_length',
            'evalBatchSize': 'eval_batch_size',
            'flashAttention': 'flash_attention',
            'offloadKVCacheToGpu': 'offload_kv_cache_to_gpu',
        }
        effective = {target: baseline[source] for source, target in names.items() if source in baseline}
        effective.update(config)
        response = await self.runtime.handle(
            httpx.Request('POST', 'http://runtime/api/v1/models/load', json={'model': key, **effective})
        )
        return response.json()

    async def inspect(self, instance):
        if self.error:
            raise HTTPException(503, 'SDK is unavailable')
        for model in self.runtime.models:
            for item in model['loaded_instances']:
                if item['id'] == instance:
                    config = item['config']
                    names = {
                        'context_length': 'contextLength',
                        'eval_batch_size': 'evalBatchSize',
                        'flash_attention': 'flashAttention',
                        'offload_kv_cache_to_gpu': 'offloadKVCacheToGpu',
                    }
                    load = {target: config[source] for source, target in names.items() if source in config}
                    if 'gpu_layers' in config:
                        load['llamaCppArgumentsOverride'] = {
                            'enabled': True,
                            'overrideParameters': [{'key': '--n-gpu-layers', 'value': str(config['gpu_layers'])}],
                        }
                    return {
                        'inference': dict(self.inference),
                        'load_config': load,
                        'model_info': {'path': model['key'] + '.gguf'},
                    }
        raise HTTPException(404, 'Model is not loaded')


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.now = 0
        self.runtime = Runtime()
        self.settings = Settings(
            token='a' * 40, lms='/not-needed', idle_seconds=30, state_file=str(Path(self.directory.name) / 'state.json')
        )
        self.upstream = httpx.AsyncClient(base_url='http://runtime', transport=httpx.MockTransport(self.runtime.handle))
        self.sdk = FakeSDK(self.runtime)
        self.manager = Manager(self.settings, self.upstream, lambda: self.now, sdk=self.sdk)
        self.client = httpx.AsyncClient(
            base_url='http://agent',
            transport=httpx.ASGITransport(app=create_app(self.settings, self.manager)),
            headers={'Authorization': 'Bearer ' + self.settings.token},
        )

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.upstream.aclose()
        await self.manager.control_client.aclose()
        self.directory.cleanup()

    async def call(self, operation, **kwargs):
        return await self.client.post('/v1/runtime/' + operation, json={'model': 'gguf', **kwargs})

    async def generate(self, model='gguf', **kwargs):
        return await self.client.post('/v1/chat/completions', json={'model': model, 'messages': [], **kwargs})

    async def test_authentication_precedes_runtime_start(self):
        response = await self.client.get('/v1/models', headers={'Authorization': 'Bearer wrong'})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(self.runtime.calls, [])

    async def test_listing_does_not_load_model(self):
        response = await self.client.get('/v1/models')
        self.assertTrue(response.json()['data'][0]['mac_agent'])
        self.assertFalse(any(path.endswith('/load') for path, _ in self.runtime.calls))

    async def test_mlx_has_no_gguf_load_controls(self):
        response = await self.client.post('/v1/runtime/status', json={'model': 'mlx'})
        self.assertEqual(set(response.json()['schema']['load']), {'context_length'})
        response = await self.client.post(
            '/v1/runtime/configure', json={'model': 'mlx', 'config': {'flash_attention': True}}
        )
        self.assertEqual(response.status_code, 422)

    async def test_config_persists_without_loading(self):
        response = await self.call('configure', config={'context_length': 2048})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.manager.desired['gguf']['context_length'], 2048)
        self.assertEqual(self.runtime.models[0]['loaded_instances'], [])
        self.assertEqual(Manager(self.settings, self.upstream).desired, self.manager.desired)

    async def test_parallel_requests_load_only_once(self):
        responses = await asyncio.gather(self.generate(), self.generate())
        self.assertEqual([item.status_code for item in responses], [200, 200])
        self.assertEqual(self.runtime.counter, 1)
        self.assertEqual(self.manager.active['gguf'], 0)
        forwarded = [body for path, body in self.runtime.calls if path == '/v1/chat/completions']
        self.assertTrue(all(item['model'] == 'instance-1' for item in forwarded))

    async def test_expired_leases_eventually_release_memory(self):
        await self.call('lease', session='tab-a')
        await self.call('lease', session='tab-b')
        await self.generate()
        await self.call('release', session='tab-a')
        self.now = 60
        await self.manager.sweep()
        self.assertTrue(self.manager.owned)
        self.now = 100
        await self.manager.sweep()
        self.assertFalse(self.manager.owned)

    async def test_active_request_blocks_unload_and_reconfigure(self):
        self.runtime.block_generation = True
        task = asyncio.create_task(self.generate())
        await self.runtime.generation_started.wait()
        self.now = 100
        await self.manager.sweep()
        self.assertTrue(self.manager.owned)
        response = await self.call('configure', config={'context_length': 2048})
        self.assertEqual(response.status_code, 409)
        self.runtime.generation_finish.set()
        await task
        self.now = 131
        await self.manager.sweep()
        self.assertFalse(self.manager.owned)

    async def test_upstream_error_releases_request(self):
        self.runtime.fail_generation = True
        self.assertEqual((await self.generate()).status_code, 500)
        self.assertEqual(self.manager.active['gguf'], 0)

    async def test_cancelled_generation_releases_request(self):
        self.runtime.block_generation = True
        task = asyncio.create_task(self.generate())
        await self.runtime.generation_started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.manager.active['gguf'], 0)

    async def test_cold_runtime_starts_once_for_concurrent_requests(self):
        started = False
        commands = []
        original = self.runtime.handle

        async def handler(request):
            if not started:
                raise httpx.ConnectError('offline', request=request)
            return await original(request)

        async def command(*args):
            nonlocal started
            commands.append(args)
            await asyncio.sleep(0)
            if args[:2] == ('server', 'start'):
                started = True

        self.upstream._transport = httpx.MockTransport(handler)
        self.manager.command = command
        responses = await asyncio.gather(self.client.get('/v1/models'), self.client.get('/v1/models'))
        self.assertTrue(all(item.status_code == 200 for item in responses))
        self.assertEqual(len(commands), 2)
        self.assertIn('--bind', commands[1])
        self.assertIn('127.0.0.1', commands[1])

    async def test_container_mode_never_launches_native_commands(self):
        self.settings.start_runtime = False

        async def offline(request):
            raise httpx.ConnectError('Mac is offline', request=request)

        self.upstream._transport = httpx.MockTransport(offline)

        async def forbidden(*args):
            self.fail('Container mode must not execute a macOS command')

        self.manager.command = forbidden
        response = await self.client.get('/v1/models')
        self.assertEqual(response.status_code, 503)
        self.assertIn('container mode', response.json()['detail'])

    async def test_container_mode_uses_host_api_for_model_lifecycle(self):
        self.settings.start_runtime = False

        async def forbidden(*args):
            self.fail('Container mode must only use the native HTTP API')

        self.manager.command = forbidden
        self.assertEqual((await self.generate()).status_code, 200)
        self.now = 31
        await self.manager.sweep()
        self.assertFalse(self.manager.owned)

    async def test_runtime_url_is_configurable_without_lms(self):
        settings = Settings(
            token='a' * 40,
            start_runtime=False,
            runtime_url='http://host.docker.internal:1234',
            state_file=self.settings.state_file,
        )
        manager = Manager(settings)
        try:
            self.assertEqual(str(manager.client.base_url), 'http://host.docker.internal:1234')
        finally:
            await manager.client.aclose()

    async def test_stream_is_forwarded_and_releases_request(self):
        response = await self.generate(stream=True)
        self.assertIn('data: [DONE]', response.text)
        self.assertEqual(self.manager.active['gguf'], 0)

    async def test_reload_reports_actual_config_and_new_instance(self):
        await self.generate()
        response = await self.call('configure', config={'context_length': 2048, 'flash_attention': True})
        self.assertEqual(response.status_code, 200)
        status = response.json()
        self.assertEqual(status['managed_instance'], 'instance-2')
        self.assertEqual(status['instances'][0]['config']['context_length'], 2048)

    async def test_other_active_session_prevents_eviction(self):
        await self.generate()
        await self.call('lease', session='tab-a')
        self.assertEqual((await self.generate(model='mlx')).status_code, 409)
        await self.call('release', session='tab-a')
        self.assertEqual((await self.generate(model='mlx')).status_code, 200)
        self.assertEqual(set(self.manager.owned), {'mlx'})

    async def test_does_not_adopt_or_unload_external_instances(self):
        self.runtime.models[0]['loaded_instances'] = [dict(id='external', config={})]
        self.assertEqual((await self.generate()).status_code, 409)
        self.now = 100
        await self.manager.sweep()
        self.assertEqual(self.runtime.models[0]['loaded_instances'][0]['id'], 'external')

    async def test_recovers_owned_instances_after_restart(self):
        await self.generate()
        recovered = Manager(self.settings, self.upstream, lambda: self.now)
        self.assertEqual(recovered.owned, self.manager.owned)
        self.now = 31
        await recovered.sweep()
        self.assertFalse(recovered.owned)

    async def test_bounds_and_types_are_validated(self):
        for config in (
            {'context_length': 32769},
            {'context_length': 512.5},
            {'context_length': True},
            {'flash_attention': 'yes'},
            {'unknown': 1},
        ):
            self.assertEqual((await self.call('configure', config=config)).status_code, 422)
        for value in (float('nan'), float('inf'), -1, True):
            with self.assertRaises(HTTPException):
                validate_values({'temperature': value}, schema(self.runtime.models[0], 8192)['inference'])
        self.assertEqual((await self.generate(temperature=3)).status_code, 422)

    async def test_context_is_not_overridden_when_unset(self):
        self.assertIsNone(self.settings.context_limit)
        await self.generate()
        load = next(body for path, body in self.runtime.calls if path == '/api/v1/models/load')
        self.assertNotIn('context_length', load)

    async def test_large_context_follows_model_metadata(self):
        self.runtime.models[0]['max_context_length'] = 131072
        for context in (20000, 100000):
            response = await self.call('configure', config={'context_length': context})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['schema']['load']['context_length']['max'], 131072)
        await self.generate()
        load = next(body for path, body in self.runtime.calls if path == '/api/v1/models/load')
        self.assertEqual(load['context_length'], 100000)

    async def test_context_policy_is_opt_in(self):
        self.settings.context_limit = 8192
        response = await self.call('configure', config={'context_length': 20000})
        self.assertEqual(response.status_code, 422)
        await self.generate()
        load = next(body for path, body in self.runtime.calls if path == '/api/v1/models/load')
        self.assertEqual(load['context_length'], 8192)

    async def test_unknown_context_maximum_does_not_invent_a_cap(self):
        self.runtime.models[0]['max_context_length'] = None
        response = await self.call('status')
        self.assertNotIn('max', response.json()['schema']['load']['context_length'])
        response = await self.call('configure', config={'context_length': 100000})
        self.assertEqual(response.status_code, 200)

    async def test_prepare_reads_current_runtime_values_not_last_request(self):
        self.manager.last_inference['gguf'] = {'temperature': 1.7}
        response = await self.call('prepare')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['inference']['temperature'], 0.37)
        self.assertIs(response.json()['inference']['reasoning_effort'], False)
        self.assertEqual(response.json()['inference']['max_tokens'], -1)
        self.assertEqual(self.runtime.counter, 1)
        self.sdk.inference['temperature'] = 0.51
        self.assertEqual((await self.call('status')).json()['inference']['temperature'], 0.51)
        self.assertEqual(self.runtime.counter, 1)

    async def test_prepare_reads_an_externally_loaded_model_without_reloading(self):
        self.runtime.models[0]['loaded_instances'] = [dict(id='external', config={'context_length': 20000})]
        response = await self.call('prepare')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['runtime_load']['context_length'], 20000)
        self.assertEqual(self.runtime.counter, 0)
        self.assertFalse(self.manager.owned)

    async def test_sdk_failure_is_reported_without_fake_current_values(self):
        self.sdk.error = True
        response = await self.call('prepare')
        self.assertEqual(response.json()['inference'], {})
        self.assertIn('SDK', response.json()['settings_error'])

    async def test_reasoning_off_and_on_are_forwarded_as_explicit_parameters(self):
        self.runtime.models[0]['capabilities'] = {
            'reasoning': {'allowed_options': ['off', 'high', 'on'], 'default': 'high'}
        }
        for value in ('none', 'high'):
            response = await self.generate(reasoning_effort=value)
            self.assertEqual(response.status_code, 200)
            forwarded = [body for path, body in self.runtime.calls if path == '/v1/chat/completions'][-1]
            self.assertEqual(forwarded['reasoning_effort'], value)
        self.assertEqual((await self.generate(reasoning_effort='invalid')).status_code, 422)
        fields = (await self.call('status')).json()['schema']['inference']['reasoning_effort']
        self.assertFalse(fields['disabled'])
        self.assertEqual(fields['off_value'], 'none')
        self.assertEqual(fields['on_value'], 'high')

    async def test_reasoning_on_off_model_uses_openai_binary_aliases(self):
        self.runtime.models[0]['capabilities'] = {'reasoning': {'allowed_options': ['off', 'on'], 'default': 'on'}}
        response = await self.generate(reasoning_effort='on')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            [body for path, body in self.runtime.calls if path == '/v1/chat/completions'][-1]['reasoning_effort'],
            'medium',
        )

    async def test_reasoning_cannot_claim_off_when_model_does_not_support_it(self):
        self.runtime.models[0]['capabilities'] = {'reasoning': {'allowed_options': ['high'], 'default': 'high'}}
        fields = (await self.call('status')).json()['schema']['inference']['reasoning_effort']
        self.assertTrue(fields['disabled'])
        self.assertEqual((await self.generate(reasoning_effort='none')).status_code, 422)

    async def test_exact_gpu_layers_are_saved_applied_and_read_back(self):
        await self.call('prepare')
        response = await self.call('configure', config={'gpu_layers': 21, 'context_length': 20000})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.sdk.loads[-1][1]['gpu_layers'], 21)
        self.assertEqual(response.json()['runtime_load']['gpu_layers'], 21)
        self.assertNotIn('gpu_layers', schema(self.runtime.models[1])['load'])

    async def test_gpu_layer_readback_handles_ratios_and_external_argument_values(self):
        self.assertEqual(gpu_setting({'gpu': {'ratio': 0.75}}, 33), 25)
        self.assertEqual(gpu_setting({'gpu': {'ratio': 'off'}}, None), 0)
        self.assertIsNone(gpu_setting({'gpu': {'ratio': 'auto'}}, 33))
        for value, expected in [('all', 33), ('-1', 33), ('0', 0), ('auto', None)]:
            load = {'llamaCppArgumentsOverride': {
                'enabled': True, 'overrideParameters': [{'key': '-ngl', 'value': value}]
            }}
            self.assertEqual(gpu_setting(load, 33), expected)

    async def test_docker_starts_llmster_through_launcher_and_retries_runtime(self):
        self.settings.start_runtime = False
        self.settings.launcher_url = 'http://launcher'
        started = False
        starts = []
        original = self.runtime.handle

        async def handler(request):
            if not started:
                raise httpx.ConnectError('offline', request=request)
            return await original(request)

        async def control(request):
            nonlocal started
            starts.append(request.url.path)
            started = True
            return httpx.Response(200, json={'started': True})

        self.upstream._transport = httpx.MockTransport(handler)
        self.manager.control_client._transport = httpx.MockTransport(control)
        responses = await asyncio.gather(self.client.get('/v1/models'), self.client.get('/v1/models'))
        self.assertTrue(all(item.status_code == 200 for item in responses))
        self.assertEqual(starts, ['/start'])


class InstallerTests(unittest.TestCase):
    def test_docker_config_preserves_token_and_uses_host_file_ownership(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / 'configure-docker.py'
            shutil.copyfile(Path(__file__).with_name('configure-docker.py'), script)
            with patch('sys.argv', [str(script), '--no-launcher']), redirect_stdout(io.StringIO()) as output:
                runpy.run_path(str(script), run_name='__main__')
                path = root / 'docker-config/config.json'
                config = json.loads(path.read_text())
                self.assertFalse(config['start_runtime'])
                self.assertEqual(config['runtime_url'], 'http://host.docker.internal:1234')
                self.assertEqual(config['state_file'], '/data/state.json')
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertNotIn(config['token'], output.getvalue())
                self.assertIn('LOCAL_UID=', (root / '.env').read_text())
                runpy.run_path(str(script), run_name='__main__')
                self.assertEqual(json.loads(path.read_text())['token'], config['token'])

    def test_runtime_only_installs_llmster_startup_without_python_environment(self):
        with tempfile.TemporaryDirectory(prefix='mac runtime ') as directory:
            home = Path(directory)
            lms = home / 'lms'
            lms.touch()
            args = ['install.py', '--runtime-only', '--lms', str(lms), '--bind', '0.0.0.0']
            with (
                patch.object(installer.sys, 'platform', 'darwin'),
                patch.object(installer.Path, 'home', return_value=home),
                patch.object(installer.sys, 'argv', args),
                patch.object(installer.subprocess, 'run') as command,
                redirect_stdout(io.StringIO()),
            ):
                installer.main()
                plist_path = home / 'Library/LaunchAgents/local.openwebui.llmster.plist'
                plist = plistlib.loads(plist_path.read_bytes())
                self.assertEqual(plist['ProgramArguments'][-2:], [str(lms), '0.0.0.0'])
                self.assertTrue(plist['RunAtLoad'])
                self.assertFalse((home / 'Library/Application Support/OpenWebUIModelAgent/venv').exists())
                self.assertFalse(any('pip' in call.args[0] for call in command.call_args_list))

    def test_launch_agent_uses_private_config_and_preserves_token(self):
        with tempfile.TemporaryDirectory(prefix='mac agent ') as directory:
            home = Path(directory)
            lms = home / 'lms'
            lms.touch()
            arguments = ['install.py', '--lms', str(lms), '--bind', '192.168.1.20']
            output = io.StringIO()
            with (
                patch.object(installer.sys, 'platform', 'darwin'),
                patch.object(installer.Path, 'home', return_value=home),
                patch.object(installer.sys, 'argv', arguments),
                patch.object(installer.subprocess, 'run') as command,
                redirect_stdout(output),
            ):
                installer.main()
                target = home / 'Library/Application Support/OpenWebUIModelAgent'
                config_path = target / 'config.json'
                original = json.loads(config_path.read_text())
                self.assertEqual(config_path.stat().st_mode & 0o777, 0o600)
                self.assertNotIn(original['token'], output.getvalue())
                installer.main()
                self.assertEqual(json.loads(config_path.read_text())['token'], original['token'])
                plist_path = home / 'Library/LaunchAgents/local.openwebui.model-agent.plist'
                plist = plistlib.loads(plist_path.read_bytes())
                self.assertEqual(plist['ProgramArguments'][-1], str(config_path))
                self.assertTrue(plist['KeepAlive'])
                self.assertEqual(command.call_args.args[0][:2], ['launchctl', 'bootstrap'])


if __name__ == '__main__':
    unittest.main()
