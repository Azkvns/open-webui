"""Install the agent as the current user's macOS LaunchAgent, without root."""

import argparse
import json
import os
import plistlib
import secrets
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bind', default='127.0.0.1', help='Use your Mac LAN IP to accept requests from a home server')
    parser.add_argument('--port', type=int, default=1235)
    parser.add_argument('--lms', type=Path, default=Path.home() / '.lmstudio/bin/lms')
    parser.add_argument('--uninstall', action='store_true')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        '--runtime-only', action='store_true', help='Install only native llmster startup for the Docker gateway'
    )
    modes.add_argument(
        '--launcher', action='store_true', help='Install the small native on-demand launcher used by Docker'
    )
    parser.add_argument('--launcher-port', type=int, default=1236)
    parser.add_argument('--runtime-port', type=int, default=1234)
    parser.add_argument('--models-dir', type=Path, default=Path.home() / '.lmstudio/models')
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('This installer requires macOS')
    label = (
        'local.openwebui.llmster-launcher'
        if args.launcher
        else 'local.openwebui.llmster'
        if args.runtime_only
        else 'local.openwebui.model-agent'
    )
    target = Path.home() / 'Library/Application Support/OpenWebUIModelAgent'
    plist = Path.home() / 'Library/LaunchAgents' / f'{label}.plist'
    domain = f'gui/{os.getuid()}'
    if args.uninstall:
        subprocess.run(['launchctl', 'bootout', domain, str(plist)], check=False)
        plist.unlink(missing_ok=True)
        print(f'Service removed. Configuration and state preserved in {target}')
        return
    if not args.lms.expanduser().is_file():
        parser.error('Install llmster first or pass the absolute path with --lms')
    if not args.launcher and not args.runtime_only and (not shutil.which('node') or not shutil.which('npm')):
        parser.error('Native gateway mode requires Node.js and npm for the official LM Studio SDK')
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(target, 0o700)
    if args.launcher:
        config_path = target / 'launcher.json'
        config = json.loads(config_path.read_text()) if config_path.exists() else {'token': secrets.token_urlsafe(32)}
        config.update(
            lms=str(args.lms.expanduser().resolve()),
            bind=args.bind,
            port=args.launcher_port,
            runtime_port=args.runtime_port,
            runtime_bind='0.0.0.0',
            models_dir=str(args.models_dir.expanduser().resolve()),
        )
        descriptor = os.open(config_path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(config, stream, indent=2)
        shutil.copyfile(Path(__file__).with_name('host_launcher.py'), target / 'host_launcher.py')
        logs = target / 'logs'
        logs.mkdir(exist_ok=True)
        plist.parent.mkdir(parents=True, exist_ok=True)
        with plist.open('wb') as stream:
            plistlib.dump(
                {
                    'Label': label,
                    'ProgramArguments': [
                        sys.executable,
                        str(target / 'host_launcher.py'),
                        '--config',
                        str(config_path),
                    ],
                    'RunAtLoad': True,
                    'KeepAlive': True,
                    'ThrottleInterval': 10,
                    'StandardOutPath': str(logs / 'launcher.stdout.log'),
                    'StandardErrorPath': str(logs / 'launcher.stderr.log'),
                    'EnvironmentVariables': {'PATH': f'{args.lms.parent}:/usr/bin:/bin:/usr/sbin:/sbin'},
                },
                stream,
            )
        subprocess.run(['launchctl', 'bootout', domain, str(plist)], check=False, capture_output=True)
        subprocess.run(['launchctl', 'bootstrap', domain, str(plist)], check=True)
        print('Native on-demand launcher installed. llmster starts only when the gateway requests it.')
        return
    if args.runtime_only:
        # A fixed shell program receives the binary path as an argument, not shell source.
        plist.parent.mkdir(parents=True, exist_ok=True)
        with plist.open('wb') as stream:
            plistlib.dump(
                {
                    'Label': label,
                    'ProgramArguments': [
                        '/bin/sh',
                        '-c',
                        '"$1" daemon up && exec "$1" server start --bind "$2" --port 1234',
                        'llmster-start',
                        str(args.lms.expanduser().resolve()),
                        args.bind,
                    ],
                    'RunAtLoad': True,
                    'KeepAlive': {'SuccessfulExit': False},
                    'ThrottleInterval': 30,
                    'EnvironmentVariables': {'PATH': f'{args.lms.parent}:/usr/bin:/bin:/usr/sbin:/sbin'},
                },
                stream,
            )
        subprocess.run(['launchctl', 'bootout', domain, str(plist)], check=False, capture_output=True)
        subprocess.run(['launchctl', 'bootstrap', domain, str(plist)], check=True)
        print('Native llmster startup installed. No gateway or Python environment was installed on the Mac.')
        return
    config_path = target / 'config.json'
    config = (
        json.loads(config_path.read_text())
        if config_path.exists()
        else {
            'token': secrets.token_urlsafe(32),
            'state_file': str(target / 'state.json'),
            'context_limit': None,
            'idle_seconds': 300,
            'lease_seconds': 90,
        }
    )
    config.update(lms=str(args.lms.expanduser().resolve()), bind=args.bind, port=args.port)
    descriptor = os.open(config_path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, 'w') as stream:
        json.dump(config, stream, indent=2)
    for name in (
        'mac_agent.py',
        'host_launcher.py',
        'runtime_sdk.py',
        'sdk_bridge.mjs',
        'package.json',
        'package-lock.json',
    ):
        shutil.copyfile(Path(__file__).with_name(name), target / name)
    subprocess.run([shutil.which('npm'), 'ci', '--omit=dev', '--ignore-scripts'], cwd=target, check=True)
    venv = target / 'venv'
    subprocess.run([sys.executable, '-m', 'venv', str(venv)], check=True)
    python = venv / 'bin/python'
    subprocess.run(
        [str(python), '-m', 'pip', 'install', '-r', str(Path(__file__).with_name('requirements.txt'))], check=True
    )
    logs = target / 'logs'
    logs.mkdir(exist_ok=True)
    plist.parent.mkdir(parents=True, exist_ok=True)
    with plist.open('wb') as stream:
        plistlib.dump(
            {
                'Label': label,
                'ProgramArguments': [str(python), str(target / 'mac_agent.py'), '--config', str(config_path)],
                'RunAtLoad': True,
                'KeepAlive': True,
                'ThrottleInterval': 10,
                'WorkingDirectory': str(target),
                'StandardOutPath': str(logs / 'stdout.log'),
                'StandardErrorPath': str(logs / 'stderr.log'),
                'EnvironmentVariables': {
                    'PATH': f'{Path(shutil.which("node")).parent}:{args.lms.parent}:/usr/bin:/bin:/usr/sbin:/sbin'
                },
            },
            stream,
        )
    subprocess.run(['launchctl', 'bootout', domain, str(plist)], check=False, capture_output=True)
    subprocess.run(['launchctl', 'bootstrap', domain, str(plist)], check=True)
    print(f'Agent installed. Connection URL: http://{args.bind}:{args.port}/v1')
    print(f'Open {config_path} locally and copy token into the WebUI connection API key.')
    print('The token is not printed. The agent starts llmster on the first authenticated model request.')


if __name__ == '__main__':
    main()
