"""Loopback-only API. Live POSTs require a per-launch token and same origin."""
import mimetypes
import secrets
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from . import service


class Inference(BaseModel):
    model_config = ConfigDict(extra='forbid')
    row_id: int
    model_id: str = 'M8_noise_aware'
    observed: list[str] = Field(default_factory=lambda: list(service.FEATURES))
    missing_rate: float = Field(0, ge=0, le=1)
    noise: float = Field(0, ge=0, le=.5)
    shift: str | None = None
    mechanism: str = 'MCAR'
    seed: int = Field(42, ge=0, le=2147483647)
    target: int = 90
    method: str = 'global'


class Episode(BaseModel):
    model_config = ConfigDict(extra='forbid')
    row_id: int
    policy: str = 'A8'
    model_id: str = 'M8_noise_aware'
    method: str = 'global'
    target: int = 90
    cost_name: str = 'B'
    budget: int = 7
    scenario: str = 'noisy'
    mask_name: str = 'weather'
    seed: int = Field(42, ge=0, le=2147483647)


def request_rejection(host, method, origin, base_url, token, expected):
    if host.split(':')[0] not in {'127.0.0.1', 'localhost', 'testserver'}:
        return 'Loopback host required'
    if method == 'POST':
        if origin and origin != base_url.rstrip('/'):
            return 'Same origin required'
        if not secrets.compare_digest(token, expected):
            return 'Launch token required'
    return None


def create_app():
    app = FastAPI(title='TERRA Research Observatory', docs_url=None, redoc_url=None)
    app.state.token = secrets.token_urlsafe(32)

    @app.middleware('http')
    async def local_only(request: Request, call_next):
        rejection = request_rejection(request.headers.get('host', ''), request.method,
            request.headers.get('origin'), str(request.base_url),
            request.headers.get('x-terra-token', ''), app.state.token)
        if rejection:
            return JSONResponse({'detail': rejection}, status_code=403)
        return await call_next(request)

    @app.exception_handler(ValueError)
    async def value_error(request, exc):
        return JSONResponse({'detail': str(exc)}, status_code=422)

    @app.exception_handler(FileNotFoundError)
    async def missing(request, exc):
        return JSONResponse({'detail': 'Required artifact missing. Restore the Phase 2 results or rebuild the dashboard package. ' + str(exc.filename)}, status_code=503)

    @app.get('/api/health')
    def health(): return {'status': 'ready', 'app': 'terra'}

    @app.get('/api/meta')
    def meta(): return {**service.metadata(), 'token': app.state.token}

    @app.get('/api/tables')
    def tables(): return service.tables()

    @app.get('/api/audit')
    def audit(): return service.audit()

    @app.get('/api/replays')
    def replays(): return service.replay_catalog()

    @app.post('/api/replay/{key}')
    def replay(key: str):
        if key not in service.replay_catalog(): raise HTTPException(404, 'Unknown saved trace')
        return service.replay_verify(key)

    @app.post('/api/infer')
    def infer(body: Inference): return service.infer(**body.model_dump())

    @app.post('/api/episode')
    def episode(body: Episode): return service.episode(**body.model_dump())

    @app.get('/api/results/{kind}')
    def results(kind: str):
        files = {'acquisition': 'final_acquisition_intervals.csv', 'reliability': 'final_reliability_intervals.csv',
            'ablation': 'final_ablation_table.csv', 'frontiers': 'accuracy_coverage_cost_frontiers.csv'}
        if kind not in files: raise HTTPException(404, 'Unknown measured result')
        import pandas as pd
        return service.clean_json(pd.read_csv(service.FINAL / files[kind]).to_dict('records'))

    @app.get('/api/figure/{name}')
    def figure(name: str):
        allowed = {p.name for p in (service.FINAL / 'figures').glob('*.png')}
        if name not in allowed: raise HTTPException(404, 'Unknown figure')
        return FileResponse(service.FINAL / 'figures' / name)

    @app.get('/api/manuscript')
    def manuscript(): return FileResponse(service.P2 / 'manuscript/Crop_Research_Manuscript.pdf', media_type='application/pdf')

    @app.post('/api/shutdown')
    def shutdown():
        callback = getattr(app.state, 'shutdown', None)
        if callback: callback()
        return {'status': 'closing'}

    dist = service.P2 / 'dashboard/frontend/dist'
    if dist.exists():
        mimetypes.add_type('image/webp', '.webp')
        app.mount('/', StaticFiles(directory=dist, html=True), name='frontend')
    return app
