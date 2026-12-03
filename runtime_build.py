"""Source fingerprint for local benchmark reproducibility, not remote attestation."""
import hashlib
from pathlib import Path

FILES = ('fastapi_app.py', 'manager.py', 'data_utils.py', 'query_extractor.py',
         'query_plan.py', 'resolved_scope.py', 'canonical_aliases.py', 'model_aliases.py',
         'contextual_variable.py', 'contextual_year.py', 'contextual_dimensions.py',
         'scientific_routing.py', 'scientific_integrity.py', 'runtime_build.py',
         'year_filters.py', 'main.py', 'record_cache.py')


def source_fingerprint(root):
    root = Path(root)
    digest = hashlib.sha256()
    missing = []
    for name in sorted(FILES):
        try:
            data = (root / name).read_bytes()
        except OSError:
            missing.append(name)
            continue
        digest.update(name.encode('utf-8') + b'\0' + hashlib.sha256(data).digest())
    return {'algorithm': 'sha256', 'manifest_version': 1,
            'source_digest': digest.hexdigest() if not missing else None,
            'files_count': len(FILES)-len(missing), 'complete': not missing,
            'missing_files': missing}
