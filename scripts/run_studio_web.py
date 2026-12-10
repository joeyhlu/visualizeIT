#!/usr/bin/env python3
"""Start the local interactive AR studio."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import webbrowser


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1', help='listen address (default: loopback)')
    parser.add_argument('--port', type=int, default=8765, help='listen port; 0 chooses a free port')
    parser.add_argument('--cache', type=Path, default=Path('.cache/hd-showcase'), help='cached CAD clip directory')
    parser.add_argument('--no-open', action='store_true', help='do not open the default browser')
    args = parser.parse_args(argv)

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from bench.studio_server import create_studio_server

    server, engine = create_studio_server(args.host, args.port, args.cache)
    try:
        host = '127.0.0.1' if args.host in ('', '0.0.0.0') else args.host
        url = f'http://{host}:{server.server_port}/'
        print(f'AR Studio: {url}', flush=True)
        if not args.no_open:
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            server.server_close()
        finally:
            engine.close()


if __name__ == '__main__':
    main()
