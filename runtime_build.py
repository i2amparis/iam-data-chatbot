"""Source fingerprint for local benchmark reproducibility, not remote attestation.

A source digest identifies the listed source and configuration files only. It is
not a dataset hash (see ``canonical_identity.cache_identity``) and not a full
dependency attestation: unlisted modules, installed packages and the data cache
are outside it.

Manifests:
- ``/query`` (legacy chatbot, ``/status`` build, benchmark ``run_info``):
  v1 covered ``LEGACY_V1_FILES``; v3 adds ``SCIENTIFIC_FILES`` so a change to
  identity resolution, scientific binding/calculation, availability or the model
  identity map changes the digest. v4 adds ``natural_scientific.py``, the
  natural-language front end of the scientific engine. v5 adds
  ``turn_intent.py``, the typed interpretation of each user turn. v6 adds
  ``answer_fulfilment.py``, the diagnostic comparison of the requested operation
  with the delivered response. v7 adds ``exclusion_guard.py``, the enforcement
  of explicit exclusions on the records a turn may use.
- Discovery API v1 (``/api/v1/capabilities``): manifest v2, unchanged. Discovery
  does not execute the scientific modules; its digest stays comparable.
"""
import hashlib
from pathlib import Path

LEGACY_V1_FILES = ('fastapi_app.py', 'manager.py', 'data_utils.py', 'query_extractor.py',
                   'query_plan.py', 'resolved_scope.py', 'canonical_aliases.py', 'model_aliases.py',
                   'contextual_variable.py', 'contextual_year.py', 'contextual_dimensions.py',
                   'scientific_routing.py', 'scientific_integrity.py', 'runtime_build.py',
                   'year_filters.py', 'main.py', 'record_cache.py')

# Scientific identity, binding, calculation and availability execution paths
# used by /query (Sprint 1A/1B), plus the model identity configuration.
SCIENTIFIC_FILES = ('canonical_identity.py', 'record_labels.py', 'runtime_context.py',
                    'scientific_binding.py', 'scientific_calculation.py', 'scientific_intent.py',
                    'model_availability.py', 'data_metadata.py', 'simple_plotter.py',
                    'natural_scientific.py', 'turn_intent.py', 'answer_fulfilment.py',
                    'exclusion_guard.py', 'config/model_identity_map.json')

FILES = LEGACY_V1_FILES + SCIENTIFIC_FILES
QUERY_MANIFEST_VERSION = 7


def _fingerprint(root, files, version):
    root = Path(root)
    digest = hashlib.sha256()
    missing = []
    for name in sorted(files):
        try:
            data = (root / name).read_bytes()
        except OSError:
            missing.append(name)
            continue
        digest.update(name.encode('utf-8') + b'\0' + hashlib.sha256(data).digest())
    return {'algorithm': 'sha256', 'manifest_version': version,
            'source_digest': digest.hexdigest() if not missing else None,
            'files_count': len(files)-len(missing), 'complete': not missing,
            'missing_files': missing}


# Discovery manifest v2 is defined on the legacy v1 list so that its digest is
# unchanged by the /query manifest extension.
DISCOVERY_FILES = LEGACY_V1_FILES + (
    'runtime_context.py', 'record_labels.py', 'discovery_v1.py', 'discovery_http.py',
    'docs/integration/discovery-v1/discovery.request.schema.json',
    'docs/integration/discovery-v1/discovery.response.schema.json',
    'docs/integration/discovery-v1/capabilities.schema.json',
    'docs/integration/discovery-v1/error.schema.json',
    'docs/integration/discovery-v1/error-status.json',
)

def source_fingerprint(root):
    return _fingerprint(root, FILES, QUERY_MANIFEST_VERSION)

def discovery_source_fingerprint(root):
    return _fingerprint(root, DISCOVERY_FILES, 2)
