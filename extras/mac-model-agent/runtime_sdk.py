"""Run the official JS SDK without exposing credentials in process arguments."""

import asyncio
import json
from pathlib import Path

from fastapi import HTTPException


class RuntimeSDK:
    def __init__(self, settings):
        self.settings = settings

    async def call(self, operation, **options):
        try:
            process = await asyncio.create_subprocess_exec(
                self.settings.node,
                str(Path(__file__).with_name('sdk_bridge.mjs')),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError as error:
            raise HTTPException(503, 'Node.js or the LM Studio SDK bridge is unavailable') from error
        payload = {
            'operation': operation,
            'url': self.settings.runtime_url or f'http://127.0.0.1:{self.settings.runtime_port}',
            'token': self.settings.runtime_token,
            **options,
        }
        try:
            stdout, _ = await asyncio.wait_for(
                process.communicate(json.dumps(payload).encode()), 600 if operation == 'load' else 30
            )
        except BaseException:
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
        try:
            result = json.loads(stdout)
        except (ValueError, UnicodeError) as error:
            raise HTTPException(503, 'LM Studio SDK returned an invalid response') from error
        if process.returncode or 'error' in result:
            raise HTTPException(503, result.get('error', 'LM Studio SDK request failed'))
        return result['result']

    async def inspect(self, instance):
        return await self.call('inspect', instance=instance)

    async def load(self, model, config, baseline):
        return await self.call('load', model=model, config=config, baseline=baseline)
