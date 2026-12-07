"""Publish a separate KS XML, changing only Component AI_result attribute values."""

from __future__ import annotations

import hashlib
import math
import os
import re
import uuid
from collections import defaultdict
from pathlib import Path
from xml.parsers import expat
from xml.sax.saxutils import escape

from apl_autotraining.nonchiprc.deployment.common import (
    atomic,
    digest,
    inside,
    now,
    read,
    sha,
)

ATTRIBUTES = re.compile(rb"""([^\s=<>/]+)\s*=\s*("[^"]*"|'[^']*')""")


def settings(context):
    options = context.settings.get('xml_export') or {}
    if (
        not isinstance(options, dict)
        or type(options.get('enabled', False)) is not bool
    ):
        raise ValueError('xml_export must be an object with boolean enabled')
    if not options.get('enabled', False):
        return None
    output = inside(
        context.runtime,
        context.root / options.get('output_root', 'runtime/xml_output'),
    )
    values = {
        label: options.get(label.lower() + '_value', label)
        for label in ('OK', 'NG')
    }
    if any(
        not isinstance(v, str) or not v or any(ord(c) < 32 for c in v)
        for v in values.values()
    ):
        raise ValueError(
            'xml_export OK/NG values must be nonempty strings without control characters'
        )
    if values['OK'] == values['NG']:
        raise ValueError('xml_export OK and NG values must differ')
    return dict(output_root=output, values=values)


def _start_tag_end(data, start):
    quote = None
    for index in range(start, len(data)):
        char = data[index]
        if quote:
            if char == quote:
                quote = None
        elif char in (34, 39):
            quote = char
        elif char == 62:
            return index + 1
    raise ValueError('Unterminated XML start tag')


def fill_component_results(data, manifest, decisions, values):
    """Use parser byte offsets; preserve every byte outside selected AI_result attributes."""
    data.decode(
        'utf-8-sig'
    )  # KS export is UTF-8; fail rather than transcode another XML encoding.
    declaration = re.match(rb'(?:\xef\xbb\xbf)?<\?xml\b.*?\?>', data, re.S)
    if declaration:
        encoding = re.search(
            rb"""encoding\s*=\s*["']([^"']+)""", declaration.group(), re.I
        )
        if encoding and encoding[1].lower().replace(b'-', b'') not in {
            b'utf8',
            b'usascii',
        }:
            raise ValueError('KS XML export supports UTF-8/ASCII XML only')
    parser = expat.ParserCreate()
    stack, edits, found, details = [], [], set(), []

    def reject_dtd(*_args):
        raise ValueError('DTD/external entities are not supported in KS XML')

    def start(tag, attributes):
        if not stack:
            if (
                tag != 'Panel'
                or attributes.get('cModel') != manifest['product']
            ):
                raise ValueError(
                    'XML product does not match prediction manifest'
                )
            if attributes.get('StationId') != manifest['station']:
                raise ValueError(
                    'XML station does not match prediction manifest'
                )
            timestamp = re.sub(r'\D', '', attributes.get('fdate', ''))[:14]
            if timestamp and timestamp != manifest['timestamp']:
                raise ValueError(
                    'XML timestamp does not match prediction manifest'
                )
        if tag == 'Component':
            board = next(
                (
                    attrs.get('imulti', '')
                    for name, attrs in reversed(stack)
                    if name == 'Board'
                ),
                '',
            )
            if not board.isdigit():
                raise ValueError('XML Component has no valid Board.imulti')
            key = (str(int(board)), attributes.get('CompName', ''))
            if key in decisions:
                if key in found:
                    raise ValueError(f'Duplicate XML component identity: {key}')
                found.add(key)
                decision = decisions[key]
                offset = parser.CurrentByteIndex
                end = _start_tag_end(data, offset)
                tag_bytes = data[offset:end]
                fields = [
                    match
                    for match in ATTRIBUTES.finditer(tag_bytes)
                    if match[1].lower() == b'ai_result'
                ]
                if len(fields) > 1:
                    raise ValueError('Ambiguous XML AI_result attribute casing')
                value = escape(
                    values[decision], {'"': '&quot;', "'": '&apos;'}
                ).encode('utf-8')
                if fields:
                    field = fields[0]
                    edits.append(
                        (
                            offset + field.start(2) + 1,
                            offset + field.end(2) - 1,
                            value,
                        )
                    )
                else:
                    insert = end - (2 if data[end - 2 : end] == b'/>' else 1)
                    edits.append(
                        (insert, insert, b' AI_result="' + value + b'"')
                    )
                details.append(
                    dict(
                        board=key[0],
                        physical_component=key[1],
                        decision=decision,
                        AI_result=values[decision],
                    )
                )
        stack.append((tag, attributes))

    parser.StartElementHandler = start
    parser.EndElementHandler = lambda _tag: stack.pop()
    parser.StartDoctypeDeclHandler = reject_dtd
    parser.ExternalEntityRefHandler = reject_dtd
    parser.Parse(data, True)
    if found != set(decisions):
        raise ValueError(
            f'Predicted components missing from XML: {sorted(set(decisions) - found)}'
        )
    output = data
    for begin, end, value in sorted(edits, reverse=True):
        output = output[:begin] + value + output[end:]
    verify = expat.ParserCreate()
    verify.StartDoctypeDeclHandler = reject_dtd
    verify.Parse(output, True)
    return output, details


def _predictions(manifest, receipt):
    if receipt.get('batch_id') != manifest['batch_id']:
        raise ValueError('Prediction receipt belongs to another batch')
    indexed = {}
    expected = {(r['component'], r['sha256']) for r in manifest['images']}
    for row in receipt['predictions']:
        key = (row['component'], row['image_sha256'])
        if row.get('product') != manifest['product'] or key not in expected:
            raise ValueError('Prediction does not belong to XML acquisition')
        if (
            row.get('decision') not in {'OK', 'NG'}
            or not row.get('model_version')
            or not row.get('backend')
        ):
            raise ValueError(
                'XML export requires a decision and actual model provenance'
            )
        if any(
            not math.isfinite(float(row[k]))
            for k in ('score', 'threshold_at_sampling')
        ):
            raise ValueError(
                'XML export requires finite inference scores and thresholds'
            )
        if key in indexed and indexed[key] != row:
            raise ValueError(
                'Ambiguous prediction versions/results for one image'
            )
        indexed[key] = row
    if set(indexed) != expected:
        raise ValueError('Incomplete image predictions; XML export blocked')
    grouped = defaultdict(list)
    for image in manifest['images']:
        grouped[(image['board'], image['physical_component'])].append(
            indexed[(image['component'], image['sha256'])]
        )
    decisions = {
        key: 'NG' if any(r['decision'] == 'NG' for r in rows) else 'OK'
        for key, rows in grouped.items()
    }
    return decisions


def export_completed(context, manifest_path, dry_run=False):
    """Retry XML delivery from saved predictions; never launch the inference engine."""
    options = settings(context)
    if options is None:
        return dict(status='DISABLED')
    manifest_path = inside(context.root, manifest_path)
    manifest = read(manifest_path)
    batch_id = manifest_path.parent.name
    if (
        manifest['batch_id'] != batch_id
        or manifest['product'] != context.product
    ):
        raise ValueError('XML export manifest identity mismatch')
    job = read(context.state / 'jobs' / (batch_id + '.json'), {})
    if job.get('status') != 'COMPLETED':
        return dict(status='WAITING_INFERENCE', batch_id=batch_id)
    status_path = context.state / 'xml_exports' / (batch_id + '.json')
    try:
        receipt_path = context.root / 'results' / (batch_id + '.json')
        receipt = read(receipt_path)
        if not receipt:
            raise ValueError('Missing completed inference receipt')
        decisions = _predictions(manifest, receipt)
        original_name = Path(manifest['xml']).name
        if Path(original_name).suffix.lower() != '.xml':
            raise ValueError('Source manifest does not contain an XML filename')
        destination = inside(
            options['output_root'],
            options['output_root']
            / manifest['product']
            / manifest['production_date']
            / batch_id
            / original_name,
        )
        fingerprint = digest(
            dict(
                manifest=manifest,
                predictions=receipt['predictions'],
                output=str(destination),
                values=options['values'],
            )
        )
        previous = read(status_path, {})
        if (
            previous.get('status') == 'COMPLETED'
            and previous.get('fingerprint') == fingerprint
        ):
            if (
                destination.is_file()
                and sha(destination) == previous['xml_sha256']
            ):
                if context.settings.get('multi_product'):
                    context.queue.mark_exported(batch_id)
                return dict(
                    status='ALREADY_EXPORTED',
                    batch_id=batch_id,
                    xml=str(destination),
                )
        source = inside(context.root, manifest_path.parent / 'source.xml')
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest['xml_sha256']:
            raise ValueError('Immutable XML snapshot changed')
        for image in manifest['images']:
            if (
                sha(
                    inside(
                        context.root,
                        manifest_path.parent / image['snapshot_relative'],
                    )
                )
                != image['sha256']
            ):
                raise ValueError('Immutable prediction image changed')
        output, details = fill_component_results(
            data, manifest, decisions, options['values']
        )
        expected_hash = hashlib.sha256(output).hexdigest()
        if destination.exists() and sha(destination) != expected_hash:
            raise ValueError(
                'Existing exported XML differs; refusing to overwrite'
            )
        if dry_run:
            return dict(
                status='PLANNED',
                batch_id=batch_id,
                xml=str(destination),
                components=len(details),
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        evidence = dict(
            batch_id=batch_id,
            original_xml=manifest['xml'],
            source_snapshot=str(source),
            source_xml_sha256=manifest['xml_sha256'],
            xml=str(destination),
            xml_sha256=expected_hash,
            inference_receipt=str(receipt_path),
            scope='Component AI_result: any evaluated image/light NG => NG; all OK => OK; Window and AOI/human fields preserved',
            results=details,
            fingerprint=fingerprint,
        )
        if manifest.get('skipped_images'):
            evidence.update(
                coverage='PARTIAL_NO_MODEL',
                skipped_images=manifest['skipped_images'],
                note='Skipped components have no AI decision; their source XML attributes are preserved.',
            )
        atomic(destination.with_name('export_manifest.json'), evidence)
        if not destination.exists():
            temporary = destination.with_name(
                destination.name + '.' + uuid.uuid4().hex + '.tmp'
            )
            try:
                with temporary.open('xb') as stream:
                    stream.write(output)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
        receipt['xml_export'] = dict(
            xml=str(destination),
            xml_sha256=expected_hash,
            components=len(details),
        )
        atomic(receipt_path, receipt)
        atomic(
            status_path, dict(status='COMPLETED', exported_at=now(), **evidence)
        )
        if context.settings.get('multi_product'):
            context.queue.mark_exported(batch_id)
        return dict(
            status='EXPORTED',
            batch_id=batch_id,
            xml=str(destination),
            components=len(details),
        )
    except Exception as exc:
        if not dry_run:
            atomic(
                status_path,
                dict(
                    status='FAILED',
                    batch_id=batch_id,
                    at=now(),
                    error=str(exc),
                    note='Inference stays COMPLETED. Fix export and retry without GPU inference.',
                ),
            )
        raise
