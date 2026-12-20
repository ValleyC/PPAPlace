#!/usr/bin/env python3
"""Create an immutable ChiPBench flow-script overlay with audited hooks.

The pinned ChiPBench/OpenROAD-flow checkout does not expose
``repair_design -max_wire_length`` or ``-max_utilization`` as make variables,
nor an explicit way to skip that pre-CTS repair pass.  This helper copies the
exact script tree, adds generic opt-in environment hooks to ``util.tcl``, and
seals a content-addressed overlay.  The source checkout is never modified.
"""

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile


PATCH_VERSION = 'repair_design_controls_v3'
SKIP_NEEDLE = (
    'proc repair_design_helper {} {\n'
    '  puts "Perform buffer insertion and gate resizing..."\n\n'
)
SKIP_REPLACEMENT = (
    'proc repair_design_helper {} {\n'
    '  puts "Perform buffer insertion and gate resizing..."\n\n'
    '  if {[env_var_exists_and_non_empty SKIP_REPAIR_DESIGN] '
    '&& $::env(SKIP_REPAIR_DESIGN) == 1} {\n'
    '    puts "Skipping pre-CTS repair_design by explicit request."\n'
    '    return\n'
    '  }\n\n'
)
NEEDLE = (
    '  append_env_var additional_args MATCH_CELL_FOOTPRINT '
    '-match_cell_footprint 0\n'
    '  log_cmd repair_design {*}$additional_args\n'
)
REPLACEMENT = (
    '  append_env_var additional_args MATCH_CELL_FOOTPRINT '
    '-match_cell_footprint 0\n'
    '  append_env_var additional_args '
    'REPAIR_DESIGN_MAX_WIRE_LENGTH -max_wire_length 1\n'
    '  append_env_var additional_args '
    'REPAIR_DESIGN_MAX_UTILIZATION -max_utilization 1\n'
    '  log_cmd repair_design {*}$additional_args\n'
)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_members(root, exclude=()):
    excluded = set(exclude)
    members = {}
    for base, directories, files in os.walk(root, followlinks=False):
        directories.sort()
        files.sort()
        for name in files:
            path = os.path.join(base, name)
            relative = os.path.relpath(path, root).replace(os.sep, '/')
            if relative in excluded:
                continue
            mode = stat.S_IMODE(os.lstat(path).st_mode)
            if os.path.islink(path):
                members[relative] = {
                    'kind': 'symlink',
                    'mode': f'{mode:04o}',
                    'target': os.readlink(path),
                }
            else:
                members[relative] = {
                    'bytes': os.path.getsize(path),
                    'kind': 'file',
                    'mode': f'{mode:04o}',
                    'sha256': _sha256(path),
                }
        for name in directories:
            path = os.path.join(base, name)
            if not os.path.islink(path):
                continue
            relative = os.path.relpath(path, root).replace(os.sep, '/')
            mode = stat.S_IMODE(os.lstat(path).st_mode)
            members[relative] = {
                'kind': 'symlink',
                'mode': f'{mode:04o}',
                'target': os.readlink(path),
            }
    return members


def _members_sha256(members):
    payload = json.dumps(
        members, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def _write_json(path, payload):
    temporary = f'{path}.tmp.{os.getpid()}'
    with open(temporary, 'w', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _remove_write_bits(path):
    if os.path.islink(path):
        return
    mode = stat.S_IMODE(os.stat(path).st_mode)
    os.chmod(path, mode & ~0o222)


def _validate_overlay(path, source_tree_sha256):
    manifest_path = os.path.join(path, 'overlay_manifest.json')
    with open(manifest_path, encoding='utf-8') as stream:
        manifest = json.load(stream)
    observed = _tree_members(path, exclude=('overlay_manifest.json',))
    if (
        manifest.get('passed') is not True
        or manifest.get('patch_version') != PATCH_VERSION
        or manifest.get('source_tree_sha256') != source_tree_sha256
        or manifest.get('members') != observed
        or stat.S_IMODE(os.stat(path).st_mode) != 0o555
        or stat.S_IMODE(os.stat(manifest_path).st_mode) != 0o444
    ):
        raise ValueError(f'invalid or stale flow-script overlay: {path}')
    return path


def prepare_overlay(source_dir, output_root):
    source_dir = os.path.abspath(os.path.expanduser(source_dir))
    output_root = os.path.abspath(os.path.expanduser(output_root))
    util_path = os.path.join(source_dir, 'util.tcl')
    if not os.path.isfile(util_path):
        raise FileNotFoundError(f'missing ChiPBench util.tcl: {util_path}')

    source_members = _tree_members(source_dir)
    source_tree_sha256 = _members_sha256(source_members)
    identity = hashlib.sha256(
        f'{PATCH_VERSION}\0{source_tree_sha256}'.encode('utf-8')
    ).hexdigest()[:20]
    os.makedirs(output_root, exist_ok=True)
    output = os.path.join(
        output_root, f'chipbench_flow_scripts_{PATCH_VERSION}_{identity}')
    if os.path.isdir(output):
        return _validate_overlay(output, source_tree_sha256)

    temporary = tempfile.mkdtemp(
        prefix=f'.{os.path.basename(output)}.tmp.', dir=output_root)
    try:
        shutil.rmtree(temporary)
        shutil.copytree(source_dir, temporary, symlinks=True)
        patched_util = os.path.join(temporary, 'util.tcl')
        with open(patched_util, encoding='utf-8') as stream:
            original = stream.read()
        if original.count(SKIP_NEEDLE) != 1:
            raise ValueError(
                'ChiPBench util.tcl repair_design helper did not match exactly')
        if original.count(NEEDLE) != 1:
            raise ValueError(
                'ChiPBench util.tcl repair_design hook did not match exactly')
        patched = original.replace(SKIP_NEEDLE, SKIP_REPLACEMENT)
        patched = patched.replace(NEEDLE, REPLACEMENT)
        with open(patched_util, 'w', encoding='utf-8', newline='') as stream:
            stream.write(patched)
            stream.flush()
            os.fsync(stream.fileno())

        # Seal every copied member while retaining executable bits required by
        # helper scripts such as non_stage_variables.py.
        for base, directories, files in os.walk(temporary, topdown=False):
            for name in files:
                _remove_write_bits(os.path.join(base, name))
            for name in directories:
                _remove_write_bits(os.path.join(base, name))

        members = _tree_members(
            temporary, exclude=('overlay_manifest.json',))
        manifest_path = os.path.join(temporary, 'overlay_manifest.json')
        _write_json(manifest_path, {
            'members': members,
            'passed': True,
            'patch_version': PATCH_VERSION,
            'patched_util_sha256': _sha256(patched_util),
            'source_tree_sha256': source_tree_sha256,
            'source_util_sha256': _sha256(util_path),
        })
        os.chmod(manifest_path, 0o444)
        os.chmod(temporary, 0o555)
        try:
            os.replace(temporary, output)
        except FileExistsError:
            os.chmod(temporary, 0o755)
            shutil.rmtree(temporary)
        return _validate_overlay(output, source_tree_sha256)
    except BaseException:
        if os.path.isdir(temporary):
            os.chmod(temporary, 0o755)
            for base, directories, files in os.walk(
                    temporary, topdown=False):
                for name in files:
                    path = os.path.join(base, name)
                    if not os.path.islink(path):
                        os.chmod(path, 0o644)
                for name in directories:
                    path = os.path.join(base, name)
                    if not os.path.islink(path):
                        os.chmod(path, 0o755)
            shutil.rmtree(temporary)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-dir', required=True)
    parser.add_argument('--output-root', required=True)
    args = parser.parse_args()
    print(prepare_overlay(args.source_dir, args.output_root))


if __name__ == '__main__':
    main()
