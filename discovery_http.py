"""Authenticated bounded transport for the read-only discovery slice."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hmac
import json
import logging
import threading
import time

from fastapi import Request, HTTPException
from fastapi.responses import JSONResponse
from discovery_v1 import (DiscoveryError, ERRORS, RETRYABLE, capabilities,
                          request_id, check_deadline)

LOG = logging.getLogger(__name__)
MAX_BODY_BYTES = 32768


def _unique(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError('duplicate key')
        obj[k] = v
    return obj


def _invalid_constant(_):
    raise ValueError('nonfinite JSON')


async def read_payload(request):
    if request.headers.get('content-type', '').split(';', 1)[0].strip().lower() != 'application/json':
        raise DiscoveryError('INVALID_REQUEST')
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BODY_BYTES:
            raise DiscoveryError('INVALID_REQUEST')
        data.extend(chunk)
    try:
        return json.loads(data.decode('utf-8'), object_pairs_hook=_unique, parse_constant=_invalid_constant)
    except (ValueError, RecursionError, UnicodeError):
        raise DiscoveryError('INVALID_REQUEST') from None


def _error(code, rid=None):
    status, message = ERRORS[code]
    return JSONResponse({'schema_version': '1.0', 'request_id': rid,
                         'code': code, 'message': message, 'retryable': code in RETRYABLE},
                        status_code=status, headers={'Cache-Control': 'no-store'})


def register_discovery_routes(app, *, key, snapshot, build, rate_limit, timeout=30.0,
                              workers=2, labeler=lambda v: v):
    """Inject runtime dependencies; legacy routes and conversation state are untouched."""
    slots = threading.BoundedSemaphore(workers)
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='iam-discovery')
    timeout = max(0.1, min(float(timeout), 120.0))

    def authorize(request):
        secret = key()
        if not secret:
            raise DiscoveryError('NOT_READY')
        supplied = request.headers.getlist('x-api-key')
        if len(supplied) != 1 or not hmac.compare_digest(supplied[0].encode('utf-8'), secret.encode('utf-8')):
            raise DiscoveryError('UNAUTHENTICATED')
        try:
            rate_limit(request)
        except HTTPException as error:
            if error.status_code == 429:
                raise DiscoveryError('RATE_LIMITED') from None
            raise

    def ready():
        generation, manifest = snapshot(), build()
        if generation is None or not manifest.get('complete') or not manifest.get('source_digest'):
            raise DiscoveryError('NOT_READY')
        return generation, manifest['source_digest']

    def unexpected():
        # Do not log request content, keys, or exception messages.
        LOG.error('discovery_v1 unexpected internal error')
        return _error('INTERNAL_ERROR')

    @app.get('/api/v1/capabilities')
    async def get_capabilities(request: Request):
        try:
            authorize(request)
            _, digest = ready()
            return JSONResponse(capabilities(digest), headers={'Cache-Control':'no-store'})
        except DiscoveryError as exc:
            return _error(exc.code)
        except Exception:
            return unexpected()

    @app.post('/api/v1/discovery')
    async def post_discovery(request: Request):
        rid = None
        deadline = time.monotonic() + timeout
        try:
            authorize(request)
            payload = await asyncio.wait_for(read_payload(request), timeout=max(0.001, deadline-time.monotonic()))
            rid = request_id(payload)
            generation, digest = ready()
            check_deadline(deadline)
            # Never enqueue more work than the service can run concurrently.
            if not slots.acquire(blocking=False):
                raise DiscoveryError('RATE_LIMITED')
            try:
                future = executor.submit(generation.discover, payload, digest, deadline, labeler)
            except BaseException:
                slots.release()
                raise
            future.add_done_callback(lambda _: slots.release())
            answer = await asyncio.wait_for(asyncio.wrap_future(future), timeout=max(0.001, deadline-time.monotonic()))
            check_deadline(deadline)
            return JSONResponse(answer, headers={'Cache-Control':'no-store'})
        except (asyncio.TimeoutError, TimeoutError):
            return _error('DEADLINE_EXCEEDED', rid)
        except DiscoveryError as exc:
            return _error(exc.code, rid)
        except Exception:
            LOG.error('discovery_v1 unexpected internal error')
            return _error('INTERNAL_ERROR', rid)

    # Return executor so tests/host can manage its lifecycle. The legacy app uses
    # one process-lifetime instance just like its existing query executor.
    return executor
