"""Pure, bounded one-XML/multiple-RS board mapping.

Called when direct identity matching finds no complete component coverage. File names,
barcode prefixes, labels, and product-specific tables never decide board order.
No file, model, queue, or inference state is read or written here.
"""

import hashlib
import json
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation

POLICY = 'unique-fragment-mapping-v1'
PARTIAL_POLICY = 'unique-explicit-row-mapping-v1'
UUID = re.compile(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')
MAX_FRAGMENTS = 8
MAX_SEARCH_NODES = 20000


def covers_components(expected_types, actual_types):
    """A partial, identity-compatible RS is not a complete one-to-one record.

    Keys may be physical XML names or canonical base@board names; both callers
    compare their own original, unshifted keys. Labels never decide identity.
    """
    return bool(expected_types) and all(
        part and actual_types.get(key) == part
        for key, part in expected_types.items()
    )


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(',', ':')
        ).encode('utf-8')
    ).hexdigest()


def cycle(value):
    if value is None or not str(value).strip():
        return None
    try:
        number = Decimal(str(value).strip())
        return number if number.is_finite() else None
    except InvalidOperation:
        return None


def runs(numbers):
    result = []
    for value in sorted(numbers):
        if not result or value != result[-1][-1] + 1:
            result.append([value])
        else:
            result[-1].append(value)
    return result


def infer(xml, records):
    """Return UNIQUE only after exhaustive search leaves exactly one mapping.

    Canonical inputs contain product/time/station, boards, components (XML),
    rows (RS), and optional cycle_time. Rows contain base/board/type. The actual
    local board ranges determine block sizes; no assumed seven-board layout.
    Every XML component and RS component must agree under the whole mapping.
    """
    result = dict(
        policy=POLICY, status='NOT_APPLICABLE', mappings=[], search_nodes=0
    )
    if len(records) < 2:
        return result
    if len(records) > MAX_FRAGMENTS:
        return dict(result, status='SEARCH_LIMIT')
    identity = tuple(xml.get(k) for k in ('product', 'time', 'station'))
    if any(
        tuple(r.get(k) for k in ('product', 'time', 'station')) != identity
        for r in records
    ):
        return dict(result, status='ACQUISITION_MISMATCH')
    xc = cycle(xml.get('cycle_time'))
    rc = [cycle(r.get('cycle_time')) for r in records]
    known = [v for v in [xc, *rc] if v is not None]
    if len(set(known)) > 1:
        return dict(result, status='CYCLE_MISMATCH')
    result['cycle_checked'] = xc is not None and all(v is not None for v in rc)
    try:
        actual = {int(k): str(v).strip() for k, v in xml['boards'].items()}
        comps = xml['components']
        local = [sorted(int(k) for k in r['boards']) for r in records]
        if len(actual) != len(xml['boards']):
            raise ValueError('Duplicate numeric XML board')
        for i, r in enumerate(records):
            if (
                not local[i]
                or len(local[i]) != len(r['boards'])
                or len(runs(local[i])) != 1
            ):
                raise ValueError('Missing/non-contiguous RS board layout')
            for key, row in r['rows'].items():
                if (
                    int(row['board']) not in local[i]
                    or not row.get('type')
                    or key != row['base'] + '@' + str(int(row['board']))
                ):
                    raise ValueError('Invalid RS component identity')
        for key, row in comps.items():
            if (
                not row.get('type')
                or int(row['board']) not in actual
                or key != row['base'] + '@' + str(int(row['board']))
            ):
                raise ValueError('Invalid XML component identity')
    except (KeyError, TypeError, ValueError):
        return dict(result, status='INVALID_LAYOUT')
    total = sum(map(len, local))
    comp_boards = {int(row['board']) for row in comps.values()}
    layouts = [
        run
        for run in runs(actual)
        if len(run) == total and comp_boards <= set(run)
    ]
    if not layouts:
        return dict(result, status='INCOMPLETE_OR_INCOMPATIBLE_LAYOUT')
    by_board = defaultdict(set)
    for key, row in comps.items():
        by_board[int(row['board'])].add(key)
    solutions = []
    limit = False

    def compatible(i, start):
        r = records[i]
        offset = start - local[i][0]
        expected, mapped = set(), set()
        board_map = {str(n): str(n + offset) for n in local[i]}
        for n in local[i]:
            global_board = n + offset
            observed = actual.get(global_board, '')
            sn = str(r['boards'].get(str(n), '')).strip()
            # Real serial conflicts remain conflicts, even in the fallback.
            if (
                not observed
                or not sn
                or (not UUID.fullmatch(observed) and observed != sn)
            ):
                return None
            expected.update(by_board.get(global_board, set()))
        for row in r['rows'].values():
            key = row['base'] + '@' + str(int(row['board']) + offset)
            comp = comps.get(key)
            if comp is None or row['type'] != comp['type']:
                return None
            mapped.add(key)
        if mapped != expected:
            return None
        return dict(record_index=i, offset=offset, boards=board_map)

    def search(run, used, position, mapping):
        nonlocal limit
        result['search_nodes'] += 1
        if result['search_nodes'] > MAX_SEARCH_NODES:
            limit = True
            return
        if len(solutions) > 1:
            return
        if len(used) == len(records):
            if position == len(run):
                solutions.append(
                    dict(
                        physical_boards=list(run),
                        mappings=sorted(
                            mapping, key=lambda m: m['record_index']
                        ),
                    )
                )
            return
        for i in range(len(records)):
            if i in used or position + len(local[i]) > len(run):
                continue
            item = compatible(i, run[position])
            if item is not None:
                search(
                    run, used | {i}, position + len(local[i]), [*mapping, item]
                )
            if limit or len(solutions) > 1:
                return

    for run in layouts:
        search(run, set(), 0, [])
        if limit or len(solutions) > 1:
            break
    if limit:
        return dict(result, status='SEARCH_LIMIT')
    if len(solutions) != 1:
        return dict(
            result,
            status='AMBIGUOUS' if solutions else 'NO_UNIQUE_COMPATIBLE_MAPPING',
        )
    return dict(result, status='UNIQUE', **solutions[0])


def infer_explicit_rows(xml, records):
    """Map partial review rows using a unique block of real serial evidence.

    Unlike infer(), missing XML component rows in an RS do not defeat this
    mapping. Each record must independently have exactly one constant board
    offset supported by a real serial match, with no other real serial conflict.
    UUID placeholders, filenames, labels and barcode prefixes cannot supply
    that anchor. Returned row_keys are the only rows permitted to be adopted.
    The old complete/anchor-based algorithm remains a separate, unchanged path.
    """
    result = dict(
        policy=PARTIAL_POLICY,
        status='NOT_APPLICABLE',
        mappings=[],
        rejected_records=[],
        excluded_rows=[],
        search_nodes=0,
    )
    if not records:
        return result
    if len(records) > MAX_FRAGMENTS:
        return dict(result, status='SEARCH_LIMIT')
    identity = tuple(xml.get(k) for k in ('product', 'time', 'station'))
    if any(
        tuple(r.get(k) for k in ('product', 'time', 'station')) != identity
        for r in records
    ):
        return dict(result, status='ACQUISITION_MISMATCH')
    cycles = [
        cycle(xml.get('cycle_time')),
        *(cycle(r.get('cycle_time')) for r in records),
    ]
    if len({v for v in cycles if v is not None}) > 1:
        return dict(result, status='CYCLE_MISMATCH')
    result['cycle_checked'] = all(v is not None for v in cycles)
    try:
        actual = {int(k): str(v).strip() for k, v in xml['boards'].items()}
        comps = xml['components']
        if len(actual) != len(xml['boards']):
            raise ValueError('Duplicate XML board')
        for key, row in comps.items():
            if int(row['board']) not in actual or key != row[
                'base'
            ] + '@' + str(int(row['board'])):
                raise ValueError('Invalid XML component identity')
        local_boards = []
        for r in records:
            numbers = sorted(int(k) for k in r['boards'])
            if (
                not numbers
                or len(numbers) != len(r['boards'])
                or len(runs(numbers)) != 1
            ):
                raise ValueError('Missing/non-contiguous RS board layout')
            for key, row in r['rows'].items():
                if int(row['board']) not in numbers or key != row[
                    'base'
                ] + '@' + str(int(row['board'])):
                    raise ValueError('Invalid RS component identity')
            local_boards.append(numbers)
    except (KeyError, TypeError, ValueError):
        return dict(result, status='INVALID_LAYOUT')

    owners = defaultdict(list)
    board_serials = defaultdict(set)
    for i, r in enumerate(records):
        numbers = local_boards[i]
        offsets = {
            global_board - n
            for n in numbers
            for global_board, sn in actual.items()
            if sn
            and not UUID.fullmatch(sn)
            and sn == str(r['boards'][str(n)]).strip()
        }
        possible = []
        for offset in sorted(offsets):
            result['search_nodes'] += 1
            if result['search_nodes'] > MAX_SEARCH_NODES:
                return dict(result, status='SEARCH_LIMIT', mappings=[])
            mapping = {str(n): str(n + offset) for n in numbers}
            if all(
                actual.get(n + offset)
                and str(r['boards'][str(n)]).strip()
                and (
                    actual[n + offset] == str(r['boards'][str(n)]).strip()
                    or UUID.fullmatch(actual[n + offset])
                )
                for n in numbers
            ):
                possible.append(mapping)
        if len(possible) != 1:
            result['rejected_records'].append(
                dict(
                    record_index=i,
                    reason='AMBIGUOUS_SERIAL_BLOCK'
                    if possible
                    else 'NO_UNIQUE_SERIAL_BLOCK',
                )
            )
            continue
        mapping = possible[0]
        item = dict(
            record_index=i,
            offset=int(next(iter(mapping.values()))) - numbers[0],
            boards=mapping,
            row_keys=[],
            exact_serials=sum(
                actual[int(g)] == str(r['boards'][n]).strip()
                and not UUID.fullmatch(actual[int(g)])
                for n, g in mapping.items()
            ),
        )
        result['mappings'].append(item)
        for n, g in mapping.items():
            board_serials[g].add(str(r['boards'][n]).strip())
        for key, row in r['rows'].items():
            target = row['base'] + '@' + mapping[row['board']]
            comp = comps.get(target)
            if (
                not comp
                or not comp.get('type')
                or row.get('type') != comp['type']
            ):
                result['excluded_rows'].append(
                    dict(
                        record_index=i,
                        component=key,
                        reason='COMPONENT_OR_TYPE_MISMATCH',
                    )
                )
                continue
            item['row_keys'].append(key)
            owners[target].append((item, key))

    # Different serial claims for an overlapping physical block are not two
    # independent fragments that can be mixed together.
    if any(len(serials) > 1 for serials in board_serials.values()):
        return dict(
            result, status='CONFLICTING_FRAGMENT_IDENTITIES', mappings=[]
        )
    for target, sources in owners.items():
        if len(sources) > 1:
            for item, key in sources:
                item['row_keys'].remove(key)
                result['excluded_rows'].append(
                    dict(
                        record_index=item['record_index'],
                        component=key,
                        reason='OVERLAPPING_COMPONENT_EVIDENCE',
                    )
                )
    if not any(item['row_keys'] for item in result['mappings']):
        return dict(result, status='NO_MAPPED_COMPONENTS')
    return dict(result, status='UNIQUE')


def resolve(xml, records):
    """Preserve complete mappings; extend only with independent serial proof."""
    complete = infer(xml, records)
    if complete['status'] == 'UNIQUE':
        return complete
    partial = infer_explicit_rows(xml, records)
    if partial['status'] == 'UNIQUE':
        return partial
    return dict(complete, explicit_row_attempt=partial)
