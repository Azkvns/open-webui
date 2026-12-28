"""Authenticated OpenAI gateway and session-aware llmster supervisor. One worker only."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import math
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from host_launcher import gguf_layers
from pydantic import BaseModel, ConfigDict, Field
from runtime_sdk import RuntimeSDK
from starlette.background import BackgroundTask

log = logging.getLogger(__name__)


class Settings(BaseModel):
    model_config = ConfigDict(extra='forbid')
    token: str = Field(min_length=32)
    lms: str = ''
    start_runtime: bool = True
    runtime_url: str | None = None
    bind: str = '127.0.0.1'
    port: int = Field(default=1235, ge=1, le=65535)
    runtime_port: int = Field(default=1234, ge=1, le=65535)
    runtime_token: str = ''
    node: str = 'node'
    launcher_url: str | None = None
    launcher_token: str = ''
    models_dir: str = str(Path.home() / '.lmstudio/models')
    idle_seconds: int = Field(default=300, ge=0)
    lease_seconds: int = Field(default=90, ge=30, le=600)
    context_limit: int | None = Field(default=None, ge=1)
    state_file: str


class ModelRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    model: str = Field(min_length=1, max_length=1024)
    session: str | None = Field(default=None, max_length=200)
    config: dict | None = None


def number(label, minimum, maximum, step=1, initial=None):
    result = dict(label=label, kind='number', min=minimum, step=step)
    if maximum is not None:
        result['max'] = maximum
    if initial is not None:
        result['initial'] = initial
    return result


def schema(model, context_limit=None):
    maximum = model.get('max_context_length')
    if context_limit is not None:
        maximum = min(maximum, context_limit) if maximum is not None else context_limit
    # Context bounds come from the model. A separate policy cap is opt-in.
    instances = model.get('loaded_instances', [])
    current_context = instances[0].get('config', {}).get('context_length') if instances else None
    inference = {
        'temperature': number('Temperature', 0, 2, 0.01, 0.8),
        'top_p': number('Top P', 0, 1, 0.01, 0.95),
        'top_k': number('Top K', 0, 1000, 1, 40),
        'max_tokens': number('Maximum response tokens', -1, maximum, 1, min(1024, maximum) if maximum else 1024),
        'repeat_penalty': number('Repetition penalty', 0, 2, 0.01, 1.1),
        'presence_penalty': number('Presence penalty', -2, 2, 0.01, 0),
        'frequency_penalty': number('Frequency penalty', -2, 2, 0.01, 0),
    }
    load = {'context_length': number('Context length', 1, maximum, 1, current_context or maximum)}
    reasoning = (model.get('capabilities') or {}).get('reasoning')
    if reasoning:
        options = reasoning.get('allowed_options', [])
        preferred = reasoning.get('default')
        enabled = [option for option in options if option not in ('off', 'none')]
        # OpenAI's binary transport alias for on is medium; off is none.
        on_value = preferred if preferred in enabled else next(iter(enabled), None)
        on_value = 'medium' if on_value == 'on' else on_value
        inference['reasoning_effort'] = {
            'label': 'Reasoning',
            'kind': 'bool',
            'on_value': on_value,
            'off_value': 'none',
            'choices': [
                *(['none'] if any(value in options for value in ('off', 'none')) else []),
                *dict.fromkeys(('medium' if value == 'on' else value) for value in enabled),
            ],
            'disabled': not (enabled and any(value in options for value in ('off', 'none'))),
        }
    if model.get('format') == 'gguf':
        load.update(
            {
                'eval_batch_size': number('Prompt batch size', 1, 1024, 1, 512),
                'flash_attention': dict(label='Flash Attention', kind='bool', initial=True),
                'offload_kv_cache_to_gpu': dict(label='KV cache on GPU', kind='bool', initial=True),
                'gpu_layers': number('GPU layers', 0, model.get('_gpu_layer_count')),
            }
        )
    return {'inference': inference, 'load': load}


def validate_values(values, fields):
    for key, value in values.items():
        spec = fields.get(key)
        if spec is None:
            raise HTTPException(422, f'Unsupported parameter: {key}')
        if 'choices' in spec:
            valid = isinstance(value, str) and value in spec['choices']
        elif spec['kind'] == 'bool':
            valid = isinstance(value, bool)
        else:
            valid = (
                type(value) in (float, int)
                and (type(value) is int or math.isfinite(value))
                and spec['min'] <= value
                and (spec.get('max') is None or value <= spec['max'])
                and (spec['step'] != 1 or value == int(value))
            )
        if key == 'max_tokens' and value == 0:
            valid = False
        if not valid:
            raise HTTPException(422, f'Invalid value for {key}')


def gpu_setting(load, count):
    override = load.get('llamaCppArgumentsOverride', {})
    for parameter in reversed(override.get('overrideParameters', []) if override.get('enabled') else []):
        if parameter.get('key') in ('--n-gpu-layers', '-ngl', '--gpu-layers'):
            value = str(parameter.get('value', ''))
            if value in ('all', '-1'):
                return count
            try:
                return max(0, int(value))
            except ValueError:
                return None
    ratio = load.get('gpu', {}).get('ratio')
    if ratio == 'off' or ratio == 0:
        return 0
    if count is not None and (ratio == 'max' or type(ratio) in (float, int)):
        return count if ratio == 'max' else math.floor(count * ratio + 0.5)
    return None


def normalize_reasoning(body, fields):
    spec = fields.get('reasoning_effort')
    if not spec:
        return
    aliases = {'off': 'none', 'on': spec['on_value']}
    value = body.get('reasoning_effort')
    if isinstance(value, str) and value in aliases:
        body['reasoning_effort'] = aliases[value]


class Manager:
    def __init__(self, settings, client=None, clock=time.monotonic, sdk=None, control_client=None):
        self.settings = settings
        self.client = client or httpx.AsyncClient(
            base_url=settings.runtime_url or f'http://127.0.0.1:{settings.runtime_port}',
            headers={'Authorization': f'Bearer {settings.runtime_token}'} if settings.runtime_token else {},
            timeout=httpx.Timeout(600, connect=10),
            trust_env=False,
        )
        self.clock = clock
        self.sdk = sdk or RuntimeSDK(settings)
        self.control_client = control_client or httpx.AsyncClient(
            base_url=settings.launcher_url or 'http://127.0.0.1:1236',
            headers={'Authorization': f'Bearer {settings.launcher_token}'},
            trust_env=False,
            timeout=130,
        )
        self.lock = asyncio.Lock()
        self.start_lock = asyncio.Lock()
        self.ready = False
        self.leases = {}
        self.active = {}
        self.last_used = {}
        self.desired = {}
        self.baselines = {}
        self.owned = {}
        self.last_inference = {}
        path = Path(settings.state_file)
        if path.exists():
            state = json.loads(path.read_text())
            self.desired = state.get('desired', {})
            self.baselines = state.get('baselines', {})
            self.owned = state.get('owned', {})
            self.last_used = {key: clock() for key in self.owned}

    def save(self):
        path = Path(self.settings.state_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        fd = os.open(temporary, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
        with os.fdopen(fd, 'w') as stream:
            json.dump({'desired': self.desired, 'owned': self.owned, 'baselines': self.baselines}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)

    async def command(self, *args):
        process = await asyncio.create_subprocess_exec(
            self.settings.lms,
            *args,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await asyncio.wait_for(process.wait(), 60)
        except BaseException:
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
        if process.returncode:
            raise HTTPException(503, 'llmster command failed; check the local lms installation')

    async def ensure_runtime(self):
        async with self.start_lock:
            try:
                response = await self.client.get('/api/v1/models', timeout=3)
                if response.status_code == 401:
                    raise HTTPException(503, 'Invalid LM Studio runtime token')
                if response.is_success:
                    self.ready = True
                    return
            except httpx.TransportError:
                pass
            if self.settings.launcher_url:
                try:
                    response = await self.control_client.post('/start', json={})
                    response.raise_for_status()
                except httpx.HTTPError as error:
                    raise HTTPException(503, 'The native Mac launcher could not start llmster') from error
            elif not self.settings.start_runtime:
                raise HTTPException(
                    503, 'Start llmster and its HTTP server on the Mac; container mode cannot launch macOS processes'
                )
            else:
                if not self.settings.lms:
                    raise HTTPException(503, 'Set the local lms path or use start_runtime=false')
                await self.command('daemon', 'up')
                await self.command('server', 'start', '--bind', '127.0.0.1', '--port', str(self.settings.runtime_port))
            await self.wait_runtime()
            self.ready = True

    async def wait_runtime(self):
        try:
            for attempt in range(50):
                try:
                    response = await self.client.get('/api/v1/models', timeout=3)
                    response.raise_for_status()
                    return
                except httpx.TransportError:
                    if attempt == 49:
                        raise
                    await asyncio.sleep(0.2)
        except httpx.HTTPError as error:
            raise HTTPException(503, 'LM Studio native v1 API is unavailable') from error

    async def api(self, path, body=None):
        try:
            response = await (self.client.get(path) if body is None else self.client.post(path, json=body))
            if response.is_error:
                raise HTTPException(response.status_code, 'LM Studio rejected the runtime operation')
            return response.json()
        except httpx.HTTPError as error:
            raise HTTPException(503, 'LM Studio is unavailable') from error

    async def catalog(self):
        await self.ensure_runtime()
        return [model for model in (await self.api('/api/v1/models'))['models'] if model['type'] == 'llm']

    async def find(self, key):
        for model in await self.catalog():
            if model['key'] == key:
                return model
        raise HTTPException(404, 'Model not found')

    def prune(self):
        now = self.clock()
        for key in list(self.leases):
            self.leases[key] = {sid: until for sid, until in self.leases[key].items() if until > now}

    async def unload(self, key, model):
        # Never unload an instance loaded by the desktop app or a different service.
        instances = {instance['id'] for instance in model.get('loaded_instances', [])}
        instance = self.owned.get(key)
        if instance in instances:
            await self.api('/api/v1/models/unload', {'instance_id': instance})
        self.owned.pop(key, None)
        self.last_inference.pop(key, None)
        self.save()

    async def load(self, key):
        model = await self.find(key)
        instances = model.get('loaded_instances', [])
        instance = self.owned.get(key)
        if instance and any(item['id'] == instance for item in instances):
            return instance
        if instances:
            raise HTTPException(409, 'Model is already loaded outside this agent; unload it there first')
        self.prune()
        catalog = {item['key']: item for item in await self.catalog()}
        # Keep one resident LLM on a 16 GB machine. Do not silently evict another session.
        for other in list(self.owned):
            if other == key:
                continue
            if self.active.get(other) or self.leases.get(other):
                raise HTTPException(409, 'Another model has active sessions; close them before switching')
            if other in catalog:
                await self.unload(other, catalog[other])
                catalog[other]['loaded_instances'] = []
        if any(item.get('loaded_instances') and item['key'] != key for item in catalog.values()):
            raise HTTPException(409, 'Another LLM is loaded outside this agent; unload it first')
        config = dict(self.desired.get(key, {}))
        if self.settings.context_limit is not None and 'context_length' not in config:
            config['context_length'] = min(
                self.settings.context_limit, model.get('max_context_length') or self.settings.context_limit
            )
        validate_values(config, schema(model, self.settings.context_limit)['load'])
        result = await self.sdk.load(key, config, self.baselines.get(key, {}))
        self.owned[key] = result['instance_id']
        self.last_used[key] = self.clock()
        self.save()
        return result['instance_id']

    async def status(self, key):
        async with self.lock:
            model = await self.find(key)
            snapshot = await self.inspect(model)
            self.prune()
            return {
                'model': key,
                'format': model.get('format'),
                'instances': model.get('loaded_instances', []),
                'desired': self.desired.get(key, {}),
                'managed_instance': self.owned.get(key),
                'last_inference': self.last_inference.get(key, {}),
                'inference': snapshot.get('inference', {}),
                'inference_disabled': snapshot.get('inference_disabled', []),
                'runtime_load': snapshot.get('runtime_load', {}),
                'settings_error': snapshot.get('error'),
                'active_requests': self.active.get(key, 0),
                'sessions': len(self.leases.get(key, {})),
                'idle_seconds': self.settings.idle_seconds,
                'schema': schema(model, self.settings.context_limit),
            }

    async def inspect(self, model):
        instances = model.get('loaded_instances', [])
        if not instances:
            return {}
        instance = next((item for item in instances if item['id'] == self.owned.get(model['key'])), instances[0])
        try:
            snapshot = await self.sdk.inspect(instance['id'])
        except (HTTPException, OSError, TimeoutError) as error:
            return {'error': getattr(error, 'detail', 'Could not read runtime settings through the SDK')}
        load = snapshot.get('load_config', {})
        names = {
            'contextLength': 'context_length',
            'evalBatchSize': 'eval_batch_size',
            'flashAttention': 'flash_attention',
            'offloadKVCacheToGpu': 'offload_kv_cache_to_gpu',
        }
        actual = {target: load[source] for source, target in names.items() if source in load}
        if model.get('format') == 'gguf':
            path = snapshot.get('model_info', {}).get('path')
            metadata = await self.model_layers(path)
            count = metadata.get('gpu_layer_count')
            if count is not None:
                model['_gpu_layer_count'] = count
            layers = gpu_setting(load, count)
            if layers is not None:
                actual['gpu_layers'] = layers
        snapshot['runtime_load'] = actual
        return snapshot

    async def model_layers(self, path):
        if not path:
            return {}
        try:
            if self.settings.launcher_url:
                response = await self.control_client.get('/metadata', params={'path': path})
                response.raise_for_status()
                return response.json()
            return gguf_layers(Path(self.settings.models_dir) / path)
        except (OSError, ValueError, httpx.HTTPError):
            return {}

    async def sweep(self):
        async with self.lock:
            self.prune()
            # Do not start llmster just to poll idle state.
            if not self.owned:
                return
            try:
                response = await self.client.get('/api/v1/models', timeout=3)
                if not response.is_success:
                    return
                catalog = {item['key']: item for item in response.json()['models']}
            except httpx.HTTPError:
                return
            for key in list(self.owned):
                if self.active.get(key) or self.leases.get(key):
                    self.last_used[key] = self.clock()
                elif self.clock() - self.last_used.get(key, self.clock()) >= self.settings.idle_seconds:
                    if key in catalog:
                        await self.unload(key, catalog[key])

    async def finish(self, key, response):
        try:
            await response.aclose()
        finally:
            async with self.lock:
                self.active[key] -= 1
                self.last_used[key] = self.clock()


def create_app(settings, manager=None):  # noqa: C901 - the factory registers independent HTTP handlers
    manager = manager or Manager(settings)

    async def auth(request: Request):
        if not secrets.compare_digest(request.headers.get('authorization', ''), f'Bearer {settings.token}'):
            raise HTTPException(401, 'Invalid agent token')

    @asynccontextmanager
    async def lifespan(app):
        async def reap():
            while True:
                await asyncio.sleep(10)
                try:
                    await manager.sweep()
                except Exception:
                    log.exception('Failed to unload an idle model')

        task = asyncio.create_task(reap())
        yield
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await manager.client.aclose()
        await manager.control_client.aclose()

    app = FastAPI(lifespan=lifespan, dependencies=[Depends(auth)], docs_url=None, redoc_url=None, openapi_url=None)

    @app.get('/v1/models')
    async def models():
        return {
            'object': 'list',
            'data': [
                {
                    'id': item['key'],
                    'name': item.get('display_name', item['key']),
                    'object': 'model',
                    'owned_by': 'local',
                    'mac_agent': True,
                    'format': item.get('format'),
                }
                for item in await manager.catalog()
            ],
        }

    @app.post('/v1/runtime/status')
    async def status(body: ModelRequest):
        return await manager.status(body.model)

    @app.post('/v1/runtime/prepare')
    async def prepare(body: ModelRequest):
        async with manager.lock:
            model = await manager.find(body.model)
            if not model.get('loaded_instances'):
                await manager.load(body.model)
        return await manager.status(body.model)

    @app.post('/v1/runtime/lease')
    async def lease(body: ModelRequest):
        if not body.session:
            raise HTTPException(422, 'session is required')
        async with manager.lock:
            await manager.find(body.model)
            manager.prune()
            manager.leases.setdefault(body.model, {})[body.session] = manager.clock() + settings.lease_seconds
            manager.last_used[body.model] = manager.clock()
        return {'ok': True}

    @app.post('/v1/runtime/release')
    async def release(body: ModelRequest):
        async with manager.lock:
            manager.leases.get(body.model, {}).pop(body.session, None)
            manager.last_used[body.model] = manager.clock()
        return {'ok': True}

    @app.post('/v1/runtime/configure')
    async def configure(body: ModelRequest):
        async with manager.lock:
            model = await manager.find(body.model)
            snapshot = await manager.inspect(model)
            if body.config is None:
                raise HTTPException(422, 'config is required')
            validate_values(body.config, schema(model, settings.context_limit)['load'])
            if manager.active.get(body.model):
                raise HTTPException(409, 'Wait for generation to finish before changing load settings')
            # This operation is an explicit reload, never an implicit side effect of moving a slider.
            if model.get('loaded_instances') and body.model not in manager.owned:
                raise HTTPException(409, 'Model is not managed by this agent')
            manager.desired[body.model] = body.config
            if snapshot.get('load_config') and body.model not in manager.baselines:
                manager.baselines[body.model] = snapshot['load_config']
            manager.save()
            if body.model in manager.owned:
                await manager.unload(body.model, model)
                await manager.load(body.model)
        return await manager.status(body.model)

    @app.post('/v1/chat/completions')
    async def completions(body: dict):
        key = body.get('model')
        if not isinstance(key, str) or not key or len(key) > 1024:
            raise HTTPException(422, 'model is required')
        async with manager.lock:
            model = await manager.find(key)
            fields = schema(model, settings.context_limit)['inference']
            normalize_reasoning(body, fields)
            values = {name: body[name] for name in fields if name in body and body[name] is not None}
            validate_values(values, fields)
            instance = await manager.load(key)
            body['model'] = instance
            manager.active[key] = manager.active.get(key, 0) + 1
            manager.last_inference[key] = values
        try:
            upstream = await manager.client.send(
                manager.client.build_request('POST', '/v1/chat/completions', json=body),
                stream=True,
            )
        except BaseException as error:
            async with manager.lock:
                manager.active[key] -= 1
                manager.last_used[key] = manager.clock()
            if isinstance(error, httpx.HTTPError):
                raise HTTPException(503, 'LM Studio generation service is unavailable') from error
            raise
        cleanup_task = None

        async def finish():
            nonlocal cleanup_task
            if cleanup_task is None:
                cleanup_task = asyncio.create_task(manager.finish(key, upstream))
            await asyncio.shield(cleanup_task)

        if upstream.is_error or not body.get('stream'):
            try:
                content = await upstream.aread()
                return Response(
                    content,
                    status_code=upstream.status_code,
                    media_type=upstream.headers.get('content-type', 'application/json'),
                )
            finally:
                await finish()

        async def stream():
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await finish()

        return StreamingResponse(
            stream(),
            status_code=upstream.status_code,
            media_type='text/event-stream',
            background=BackgroundTask(finish),
        )

    return app


if __name__ == '__main__':
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    settings = Settings.model_validate_json(args.config.read_text())
    uvicorn.run(create_app(settings), host=settings.bind, port=settings.port, workers=1)
