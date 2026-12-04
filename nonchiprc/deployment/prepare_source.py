"""Resolve a KS delivery root and stage confirmed initial OK into this deployment."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import shutil
import uuid
from common import atomic, digest, inside, now, read, sha


def discover(source_root, product):
    """Compatibility entry point for the KS source layout."""
    from line_adapter import load

    return load({'line_adapter': 'ks'}).discover(source_root, product)


def inspect_initial(context, source_root, policy):
    from line_adapter import load

    return load(context).inspect_initial(context, source_root, policy)


def prepare(
    context,
    source_root,
    policy,
    dry_run=False,
    *,
    persist_settings=True,
    components=None,
):
    production = context.production()
    if read(production.registry_path, {}).get('models'):
        raise RuntimeError(
            'Models already exist; initial source preparation cannot replace their training data'
        )
    plan, rows = inspect_initial(context, source_root, policy)
    if components is not None:
        requested = set(components)
        if not requested:
            raise ValueError('No missing components selected')
        rows = [row for row in rows if row['component'] in requested]
        if {row['component'] for row in rows} != requested:
            raise ValueError(
                'Missing confirmed initial OK images for requested components'
            )
        plan.update(
            side_images=len(rows),
            model_groups=len(requested),
            total_bytes=sum(row['bytes'] for row in rows),
            images_per_group_distribution=dict(
                Counter(Counter(row['component'] for row in rows).values())
            ),
        )
    if dry_run:
        return dict(status='PLANNED', **plan)
    from PIL import Image
    # Validate every selected source before committing the product directory.
    for row in rows:
        source = Path(row['source'])
        with Image.open(source) as image:
            image.verify()
        row['sha256'] = sha(source)
        info = source.stat()
        if [info.st_size, info.st_mtime_ns] != [row['bytes'], row['mtime_ns']]:
            raise ValueError(
                f'Initial source changed during validation: {source}'
            )
    fingerprint = digest(
        [(r['source'], r['relative'], r['sha256']) for r in rows] + [policy]
    )
    receipt_path = (
        context.runtime / 'initial_data_manifest.json'
        if context.product == context.settings['product']
        else context.runtime
        / 'products'
        / context.product
        / 'initial_data_manifest.json'
    )
    target = inside(context.root, plan['target'])
    receipt = read(receipt_path, {})
    if target.exists():
        if receipt.get('fingerprint') != fingerprint:
            raise RuntimeError(
                'Initial training destination already exists without a matching preparation receipt'
            )
        expected = {r['relative'] for r in rows}
        actual = {
            p.relative_to(target).as_posix()
            for p in target.rglob('*')
            if p.is_file()
        }
        if actual != expected or any(
            sha(target / r['relative']) != r['sha256'] for r in rows
        ):
            raise RuntimeError(
                'Prepared initial training files changed; refusing to overwrite'
            )
        status = 'ALREADY_PREPARED'
    else:
        stage = inside(
            context.root, context.runtime / 'initial_staging' / uuid.uuid4().hex
        )
        stage.mkdir(parents=True)
        for row in rows:
            destination = inside(stage, stage / row['relative'])
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(row['source'], destination)
            if sha(destination) != row['sha256']:
                raise ValueError(f'Initial copy hash mismatch: {destination}')
        target.parent.mkdir(parents=True, exist_ok=True)
        # The prepared receipt permits inspection/recovery if interrupted at commit.
        atomic(
            receipt_path,
            dict(
                status='STAGED',
                fingerprint=fingerprint,
                prepared_at=now(),
                plan=plan,
                records=rows,
                staging=str(stage),
            ),
        )
        stage.rename(target)
        status = 'PREPARED'
    atomic(
        receipt_path,
        dict(
            status='PREPARED',
            fingerprint=fingerprint,
            prepared_at=now(),
            plan=plan,
            records=rows,
        ),
    )
    settings = dict(context.settings)
    settings.update(
        {
            key: plan[key]
            for key in ('ks_source_root', 'aoi_source', 'rs_source')
        }
    )
    settings['initial_ok_source'] = plan['ok_source']
    settings['initial_ok_policy'] = policy
    if not persist_settings:
        pass  # Private bootstrap workspaces must never redirect the live receiver.
    elif (
        context.settings.get('multi_product')
        and context.product != context.settings['product']
    ):
        live = read(context.root / 'config/deployment.json')
        entry = live.setdefault('products', {}).setdefault(context.product, {})
        entry.update(
            production_config=str(context.config.relative_to(context.root)),
            initial_ok_source=plan['ok_source'],
            initial_ok_policy=policy,
        )
        atomic(context.root / 'config/deployment.json', live)
    else:
        persisted = dict(settings)
        if persisted.get('initial_ok_root'):
            persisted['initial_ok_source'] = None
        atomic(context.root / 'config/deployment.json', persisted)
    context.settings = settings
    # Preparation resolved all paths, including an explicit --source override.
    context._sources_resolved = True
    return dict(
        status=status,
        **plan,
        manifest=str(receipt_path),
        training_executed=False,
    )


def prepare_components(context, policy, components):
    """Add only new component folders to a private generation, preserving old data."""
    requested = set(components)
    if not requested:
        raise ValueError('No missing components selected')
    production = context.production()
    registered = {
        unit['identity']['component']
        for unit in read(production.registry_path, {})
        .get('models', {})
        .values()
    }
    if requested & registered:
        raise ValueError(
            'Refusing to prepare data for an already registered component'
        )
    plan, rows = inspect_initial(context, None, policy)
    rows = [row for row in rows if row['component'] in requested]
    if {row['component'] for row in rows} != requested:
        raise ValueError(
            'Missing confirmed initial OK images for requested components'
        )
    from PIL import Image

    for row in rows:
        source = Path(row['source'])
        with Image.open(source) as image:
            image.verify()
        row['sha256'] = sha(source)
        stat = source.stat()
        if (stat.st_size, stat.st_mtime_ns) != (row['bytes'], row['mtime_ns']):
            raise ValueError(
                f'Initial source changed during validation: {source}'
            )
    target = inside(context.root, plan['target'])
    staging = inside(
        context.root, context.runtime / 'initial_staging' / uuid.uuid4().hex
    )
    existing = set()
    for component in sorted(requested):
        destination = target / component
        group = [row for row in rows if row['component'] == component]
        if destination.exists():
            expected = {
                Path(row['relative']).relative_to(component).as_posix()
                for row in group
            }
            actual = {
                p.relative_to(destination).as_posix()
                for p in destination.rglob('*')
                if p.is_file()
            }
            if actual != expected or any(
                sha(target / row['relative']) != row['sha256'] for row in group
            ):
                raise RuntimeError(
                    'Unmodeled component training data already exists with different contents'
                )
            existing.add(component)
    for row in rows:
        if row['component'] in existing:
            continue
        destination = inside(staging, staging / row['relative'])
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(row['source'], destination)
        if sha(destination) != row['sha256']:
            raise ValueError(f'Initial copy hash mismatch: {destination}')
    for component in sorted(requested - existing):
        destination = target / component
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            (staging / component).rename(destination)
        else:
            raise RuntimeError(
                'Initial component destination changed during preparation'
            )
    if staging.exists():
        staging.rmdir()
    receipt = context.runtime / 'initial_additions_manifest.json'
    atomic(
        receipt,
        dict(
            status='PREPARED',
            prepared_at=now(),
            policy=policy,
            components=sorted(requested),
            records=rows,
        ),
    )
    return dict(
        status='PREPARED',
        manifest=str(receipt),
        side_images=len(rows),
        model_groups=len(requested),
        training_executed=False,
    )
