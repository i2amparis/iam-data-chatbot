"""Stateless exact-source discovery for contract v1. No LLM or manager calls."""
from collections import defaultdict, Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import json
import logging
import math
from pathlib import Path
import re
import time
from uuid import uuid4

from jsonschema import Draft202012Validator, FormatChecker, ValidationError

ROOT = Path(__file__).resolve().parent / 'docs/integration/discovery-v1'
FIELDS = ('workspace_code', 'variable', 'region', 'modelName', 'scenario', 'unit')
TARGETS = [*FIELDS[:-1], 'year']
UUID = re.compile(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}')
IDENTIFIER = re.compile(r'\S(?:[^\r\n]*\S)?')
YEAR = re.compile(r'(?:19|2[0-9])[0-9]{2}')
LOG = logging.getLogger(__name__)
ERRORS = {'INVALID_REQUEST': (400, 'Invalid discovery request.'),
          'UNAUTHENTICATED': (401, 'Invalid or missing service API key.'),
          'SNAPSHOT_CHANGED': (409, 'Dataset snapshot changed; start a fresh discovery.'),
          'SCOPE_TOO_BROAD': (422, 'Too many discovery options; narrow the filters.'),
          'RATE_LIMITED': (429, 'Discovery service busy; try again later.'),
          'INTERNAL_ERROR': (500, 'Discovery could not be completed.'),
          'SOURCE_CONFLICT': (503, 'Conflicting selected source observations.'),
          'NOT_READY': (503, 'Discovery service is not ready.'),
          'DEADLINE_EXCEEDED': (504, 'Discovery deadline exceeded.')}
RETRYABLE = {'RATE_LIMITED', 'NOT_READY', 'DEADLINE_EXCEEDED'}


class DiscoveryError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def request_id(payload):
    value = payload.get('request_id') if isinstance(payload, dict) else None
    return value if isinstance(value, str) and UUID.fullmatch(value) else None


def valid_identifier(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 300 or not IDENTIFIER.fullmatch(value):
        return False
    try:
        value.encode('utf-8')
    except UnicodeError:
        return False
    return True


@lru_cache(maxsize=4)
def validator(kind):
    schema = json.loads((ROOT / (kind + '.schema.json')).read_text(encoding='utf-8'))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def validate_request(payload):
    try:
        validator('discovery.request').validate(payload)
    except ValidationError:
        raise DiscoveryError('INVALID_REQUEST') from None
    if request_id(payload) is None or ('snapshot_id' in payload and not UUID.fullmatch(payload['snapshot_id'])):
        raise DiscoveryError('INVALID_REQUEST')
    if any(not valid_identifier(v) for values in payload['filters'].values() for v in values):
        raise DiscoveryError('INVALID_REQUEST')
    years = payload['years']
    if years['mode'] == 'discrete' and years['values'] != sorted(years['values']):
        raise DiscoveryError('INVALID_REQUEST')
    if years['mode'] == 'range' and years['start'] > years['end']:
        raise DiscoveryError('INVALID_REQUEST')


def check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise DiscoveryError('DEADLINE_EXCEEDED')


def numeric(value):
    # Numeric strings in the legacy cache are accepted as numeric observations.
    if value is None or isinstance(value, bool):
        return None
    try:
        n = Decimal(str(value))
        return n if n.is_finite() and math.isfinite(float(n)) else None
    except (InvalidOperation, ValueError, TypeError, OverflowError):
        return None


def selected_year_values(row, years):
    mode = years['mode']
    wanted = set(years.get('values', []))
    nested = row.get('years')
    # Do not silently overwrite contradictory nested/flat observations.
    for mapping in (row, nested if isinstance(nested, dict) else {}):
        for k, v in mapping.items():
            key = str(k)
            if not YEAR.fullmatch(key):
                continue
            y = int(key)
            if mode == 'discrete' and y not in wanted:
                continue
            if mode == 'range' and not years['start'] <= y <= years['end']:
                continue
            n = numeric(v)
            if n is not None:
                yield key, n


@dataclass(frozen=True)
class Snapshot:
    snapshot_id: str
    cache_timestamp: str | None
    indexes: tuple
    excluded_rows: int
    source_rows: int

    @classmethod
    def capture(cls, rows, timestamp):
        """Capture raw identity BEFORE runtime normalization mutates label fields.

        Only keys and references to existing immutable observation rows are indexed.
        The legacy runtime's documented immutable-data assumption is required; its
        startup label normalization does not change observation values. No source
        row is modified here. New loaded generations require a new Snapshot.
        """
        indexes = tuple(defaultdict(list) for _ in range(3))
        excluded = 0
        for row in rows:
            if not isinstance(row, dict):
                excluded += 1
                continue
            key = tuple(row.get(field) for field in FIELDS)
            if not all(valid_identifier(v) for v in key):
                excluded += 1
                continue
            item = (key, row)
            for i, index in enumerate(indexes):
                index[key[i]].append(item)
        # Tuple bucket containers prevent accidental additions by callers.
        from types import MappingProxyType
        frozen = tuple(MappingProxyType({k: tuple(v) for k, v in idx.items()}) for idx in indexes)
        LOG.info('discovery_v1 snapshot source_rows=%d excluded_invalid_identity_rows=%d', len(rows), excluded)
        return cls(str(uuid4()), timestamp or None, frozen, excluded, len(rows))

    def discover(self, request, digest, deadline, labeler=lambda v: v):
        validate_request(request)
        check_deadline(deadline)
        if request.get('snapshot_id', self.snapshot_id) != self.snapshot_id:
            raise DiscoveryError('SNAPSHOT_CHANGED')
        target = request['target']
        filters = {FIELDS.index(k): set(v) for k, v in request['filters'].items()}
        # Contract always supplies at least two of these three dimensions.
        groups = [tuple(self.indexes[i].get(v, ()) for v in values)
                  for i, values in filters.items() if i < 3]
        smallest = min(groups, key=lambda group: sum(map(len, group)))
        cells = {}
        for bucket in smallest:
            for count, (key, row) in enumerate(bucket):
                if count % 32 == 0:
                    check_deadline(deadline)
                if any(key[i] not in allowed for i, allowed in filters.items()):
                    continue
                for year, value in selected_year_values(row, request['years']):
                    series = cells.setdefault(key, {})
                    if year in series and series[year] != value:
                        raise DiscoveryError('SOURCE_CONFLICT')
                    series[year] = value
        check_deadline(deadline)
        counts = Counter()
        for i, (key, series) in enumerate(cells.items()):
            if i % 32 == 0:
                check_deadline(deadline)
            if target == 'year':
                counts.update(series.keys())
            else:
                counts[key[FIELDS.index(target)]] += 1
        if len(counts) > 500:
            raise DiscoveryError('SCOPE_TOO_BROAD')
        options = []
        for value in sorted(counts, key=lambda v: v.encode('utf-8')):
            label = labeler(value) if target == 'modelName' else value
            options.append({'value': value, 'label': label if valid_identifier(label) else value,
                            'series_count': counts[value]})
        response = {**{k: request[k] for k in ('schema_version', 'request_id', 'target', 'filters', 'years')},
                    'engine': 'iam-data-chatbot', 'status': 'ok' if options else 'no_data',
                    'options': options, 'provenance': {'snapshot_id': self.snapshot_id,
                    'cache_timestamp': self.cache_timestamp, 'source_digest': digest,
                    'matched_series_count': len(cells)}}
        validator('discovery.response').validate(response)
        check_deadline(deadline)
        return response


def capabilities(digest):
    value = {'schema_version': '1.0', 'engine': 'iam-data-chatbot',
             'discovery': {'targets': TARGETS, 'max_options': 500,
                           'year_modes': ['all', 'discrete', 'range'], 'stateful': False},
             'source_digest': digest}
    validator('capabilities').validate(value)
    return value
