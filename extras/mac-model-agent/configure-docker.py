"""Generate private container configuration on the Mac. Does not launch llmster."""

import argparse
import json
import os
import secrets
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime-url', default='http://host.docker.internal:1234')
    parser.add_argument('--launcher-url', default='http://host.docker.internal:1236')
    parser.add_argument(
        '--launcher-config',
        type=Path,
        default=Path.home() / 'Library/Application Support/OpenWebUIModelAgent/launcher.json',
    )
    parser.add_argument(
        '--no-launcher', action='store_true', help='Connect to an already-running runtime without on-demand startup'
    )
    args = parser.parse_args()
    launcher = None
    if not args.no_launcher:
        if not args.launcher_config.is_file():
            parser.error('Install the native launcher first: python3 install.py --launcher --bind 0.0.0.0')
        launcher = json.loads(args.launcher_config.read_text())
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
            'launcher_url': None if args.no_launcher else args.launcher_url,
            'launcher_token': '' if args.no_launcher else launcher['token'],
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
    print('Run docker compose up -d --build from this directory. The native launcher starts llmster on demand.')


if __name__ == '__main__':
    main()
