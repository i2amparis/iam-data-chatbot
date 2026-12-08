"""Conservative presentation checks; no changes to source observations."""
import math
import re
from collections import Counter


def comparable_unit(unit):
    """A single non-ambiguous label is required for numerical aggregation.

    This is not a unit-conversion engine or a complete unit ontology.
    """
    value = str(unit or '').strip().casefold()
    return bool(value and value not in {'multiple', 'n/a', 'na', 'unknown', 'none', 'unspecified', '-'}
                and not re.search(r'\b(?:or|unknown|unspecified|local currency)\b', value))


def signed_percent(value):
    """Keep legacy integer display for ordinary changes; never round nonzero to zero."""
    value = float(value)
    if not math.isfinite(value):
        return 'undefined'
    rounded = f'{value:+.0f}'
    if value != 0 and float(rounded) == 0:
        return f'{value:+.3g}%'
    return rounded + '%'


def common_start_pairs(pairs):
    """Use one actual starting year, not a mixture of different intervals.

    Input tuples: start, end, year, scenario, model. Choose largest cohort,
    earliest year on ties. The caller must disclose any excluded pairs.
    """
    if not pairs:
        return [], ''
    counts = Counter(str(pair[2]) for pair in pairs)
    chosen = min(counts, key=lambda year: (-counts[year], int(year)))
    result = [pair for pair in pairs if str(pair[2]) == chosen]
    excluded = len(pairs) - len(result)
    note = (f' Compared series with a common starting year {chosen}; '
            f'{excluded} series with a different starting year excluded from this calculation.'
            if excluded else '')
    return result, note
