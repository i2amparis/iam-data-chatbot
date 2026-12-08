"""Source fingerprint for local benchmark reproducibility, not remote attestation."""
import hashlib
from pathlib import Path

FILES = ('fastapi_app.py', 'manager.py', 'data_utils.py', 'query_extractor.py',
         'query_plan.py', 'resolved_scope.py', 'canonical_aliases.py', 'model_aliases.py',
         'contextual_variable.py', 'contextual_year.py', 'contextual_dimensions.py',
         'scientific_routing.py', 'scientific_integrity.py', 'runtime_build.py',
         'year_filters.py', 'main.py', 'record_cache.py')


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


# Preserve legacy manifest v1 for existing evaluators; use the extended
# discovery-specific manifest for v1 capabilities and provenance.
DISCOVERY_FILES = FILES + (
    'runtime_context.py', 'record_labels.py', 'discovery_v1.py', 'discovery_http.py',
    'docs/integration/discovery-v1/discovery.request.schema.json',
    'docs/integration/discovery-v1/discovery.response.schema.json',
    'docs/integration/discovery-v1/capabilities.schema.json',
    'docs/integration/discovery-v1/error.schema.json',
    'docs/integration/discovery-v1/error-status.json',
)

def source_fingerprint(root):
    return _fingerprint(root, FILES, 1)

def discovery_source_fingerprint(root):
    return _fingerprint(root, DISCOVERY_FILES, 2)
