"""Generate private container configuration on the Mac. Does not launch llmster."""

import argparse
import json
import os
import secrets
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime-url', default='http://host.docker.internal:1234')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    directory = root / 'docker-config'
    directory.mkdir(exist_ok=True, mode=0o700)
    state = root / 'docker-state'
    state.mkdir(exist_ok=True, mode=0o700)
    path = directory / 'config.json'
    config = json.loads(path.read_text()) if path.exists() else {'token': secrets.token_urlsafe(32)}
    config.update(
        {
            'start_runtime': False,
            'runtime_url': args.runtime_url,
            'bind': '0.0.0.0',
            'port': 1235,
            'state_file': '/data/state.json',
        }
    )
    fd = os.open(path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(config, stream, indent=2)
    fd = os.open(root / '.env', os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'w') as stream:
        stream.write(f'LOCAL_UID={os.getuid()}\nLOCAL_GID={os.getgid()}\n')
    print(f'Configuration saved to {path}')
    print(
        'Copy token into the WebUI API key field. '
        'If llmster uses API authentication, add its token as runtime_token in this file.'
    )
    print('Run docker compose up -d --build from this directory. llmster must be running natively on the Mac.')


if __name__ == '__main__':
    main()
