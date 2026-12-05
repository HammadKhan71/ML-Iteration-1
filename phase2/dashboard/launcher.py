"""Double-click launcher; no system Python/Node required in the frozen exe."""
import multiprocessing
import os
from pathlib import Path
import socket
import sys
import threading
import time
import urllib.request
import webbrowser


def main():
    multiprocessing.freeze_support()
    if not getattr(sys, 'frozen', False):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    # Keep native math threads bounded on laptops.
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ.setdefault(key, '1')
    from phase2.dashboard.backend.app import create_app
    if '--self-test' in sys.argv:
        import json
        from phase2.dashboard.backend import service
        row=service.metadata()['records'][0]
        result={'model_inference':service.infer(row,'M8_noise_aware',service.FEATURES)['stage'],
            'episode':service.episode(row,budget=0)['trace']['cost'],
            'audit':service.audit(),'replay':service.replay_verify('noisy_A8'),
            'frontend':(service.P2/'dashboard/frontend/dist/main.js').exists()}
        output=Path(sys.executable).parent/'TERRA-self-test.json' if getattr(sys,'frozen',False) else Path('phase2/dashboard/artifacts/exe_self_test.json')
        output.write_text(json.dumps(result,indent=2)+'\n')
        return
    import uvicorn
    app = create_app()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    config = uvicorn.Config(app, host='127.0.0.1', port=port, log_config=None, access_log=False)
    server = uvicorn.Server(config)
    app.state.shutdown = lambda: setattr(server, 'should_exit', True)
    url = f'http://127.0.0.1:{port}'
    def open_when_ready():
        for _ in range(120):
            try:
                with urllib.request.urlopen(url + '/api/health', timeout=1): pass
                if '--no-browser' not in sys.argv: webbrowser.open(url)
                if '--smoke' in sys.argv: server.should_exit = True
                return
            except OSError: time.sleep(.25)
        server.should_exit = True
    threading.Thread(target=open_when_ready, daemon=True).start()
    try:
        server.run()
    except Exception as exc:
        if getattr(sys, 'frozen', False):
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, str(exc), 'TERRA could not start', 0)
        raise


if __name__ == '__main__': main()
