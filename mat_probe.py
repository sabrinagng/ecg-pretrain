#!/usr/bin/env python3
"""
mat_probe.py

A lightweight MAT file inspector.
Prints summary information about a .mat file: version type, variables, shapes, dtypes,
and basic statistics for small numeric arrays.

Usage:
    python mat_probe.py /path/to/file.mat

Options:
    --stats-threshold N  Max number of elements for which to compute min/max/mean/std (default 200000)
    --max-items M        For long 1-D arrays, limit preview of first M items (default 10)
    --no-stats           Skip numeric statistics entirely
    --json               Output machine-readable JSON instead of human text

Return code is 0 on success, non-zero if file not found or unreadable.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from typing import Any, Dict


def is_hdf5(path: str) -> bool:
    try:
        with open(path, 'rb') as f:
            sig = f.read(8)
        return sig.startswith(b'\x89HDF')  # HDF5 signature
    except Exception:
        return False


def load_mat(path: str) -> Dict[str, Any]:
    """Load MAT file returning a dictionary-like structure.
    Supports classic MAT (v4/v6/v7) via scipy.io.loadmat and v7.3 (HDF5) via h5py.
    For HDF5 we return a nested dictionary of datasets and groups metadata rather than full data expansion.
    """
    if is_hdf5(path):
        import h5py
        h5f = h5py.File(path, 'r')
        return {'__hdf5__': h5f}
    else:
        from scipy.io import loadmat
        return loadmat(path, squeeze_me=True, struct_as_record=False)


def summarize_variable(name: str, val: Any, stats_threshold: int, max_items: int, include_stats: bool) -> Dict[str, Any]:
    info: Dict[str, Any] = {'name': name}
    try:
        import numpy as np

        if name in ('__header__', '__version__', '__globals__'):
            info['internal'] = True

        if hasattr(val, 'shape'):
            info['shape'] = tuple(int(x) for x in getattr(val, 'shape', ()))

        # Numpy array case
        if isinstance(val, np.ndarray):
            info['dtype'] = str(val.dtype)
            size = val.size
            info['size'] = int(size)
            if include_stats and size > 0 and size <= stats_threshold and np.issubdtype(val.dtype, np.number):
                flat = val.ravel()
                info['min'] = float(np.nanmin(flat))
                info['max'] = float(np.nanmax(flat))
                info['mean'] = float(np.nanmean(flat))
                info['std'] = float(np.nanstd(flat))
                if np.isnan(flat).any():
                    info['nan_count'] = int(np.isnan(flat).sum())
            if val.ndim == 1 and size > 0 and size <= max_items:
                info['preview'] = val.tolist()[:max_items]

        # MATLAB struct (scipy.io.matlab.mio5_params.mat_struct) or similar
        elif hasattr(val, '_fieldnames'):
            info['type'] = 'mat_struct'
            fields_summary = []
            fieldnames = getattr(val, '_fieldnames', [])
            for fname in fieldnames:
                try:
                    fval = getattr(val, fname)
                except Exception:
                    continue
                fentry: Dict[str, Any] = {'name': fname}

                # Basic shape/dtype if array-like
                if hasattr(fval, 'shape'):
                    fentry['shape'] = tuple(int(x) for x in getattr(fval, 'shape', ()))
                if isinstance(fval, np.ndarray):
                    fentry['dtype'] = str(fval.dtype)
                    fentry['size'] = int(getattr(fval, 'size', 0))

                # Nested struct: record its own fields one level deep
                if hasattr(fval, '_fieldnames'):
                    fentry['type'] = 'mat_struct'
                    sub_fields = []
                    for sname in getattr(fval, '_fieldnames', []):
                        try:
                            sval = getattr(fval, sname)
                        except Exception:
                            continue
                        sentry: Dict[str, Any] = {'name': sname}
                        if hasattr(sval, 'shape'):
                            sentry['shape'] = tuple(int(x) for x in getattr(sval, 'shape', ()))
                        if isinstance(sval, np.ndarray):
                            sentry['dtype'] = str(sval.dtype)
                            sentry['size'] = int(getattr(sval, 'size', 0))
                        elif isinstance(sval, (int, float, complex, str)):
                            sentry['type'] = type(sval).__name__
                        elif hasattr(sval, '_fieldnames'):
                            sentry['type'] = 'mat_struct'
                        else:
                            sentry['type'] = type(sval).__name__
                        sub_fields.append(sentry)
                    fentry['subfields'] = sorted(sub_fields, key=lambda x: x.get('name', ''))

                # Simple scalars / strings
                elif isinstance(fval, (int, float, complex, str)):
                    fentry['type'] = type(fval).__name__

                # Fallback for other types
                else:
                    if 'type' not in fentry:
                        fentry['type'] = type(fval).__name__

                fields_summary.append(fentry)

            info['fields'] = sorted(fields_summary, key=lambda x: x.get('name', ''))

        # Basic Python scalars
        elif isinstance(val, (int, float, complex, str)):
            info['type'] = type(val).__name__
            if isinstance(val, (int, float, complex)):
                info['value'] = float(val) if not isinstance(val, complex) else {
                    'real': float(val.real), 'imag': float(val.imag)
                }
            else:
                info['value'] = val if len(val) <= 200 else val[:200] + '…'

        # HDF5 sentinel
        elif name == '__hdf5__':
            info['hdf5'] = True

        else:
            info['type'] = type(val).__name__

    except Exception as e:
        info['error'] = f'Failed to summarize: {e}'
    return info


def summarize_hdf5(h5f, stats_threshold: int, max_items: int, include_stats: bool):
    import numpy as np
    summary = []

    def visit(name, obj):
        entry: Dict[str, Any] = {'name': name}
        if hasattr(obj, 'shape'):
            entry['shape'] = tuple(int(x) for x in obj.shape)
        if hasattr(obj, 'dtype'):
            entry['dtype'] = str(obj.dtype)
        if hasattr(obj, 'size'):
            entry['size'] = int(obj.size)
            if include_stats and obj.size > 0 and obj.size <= stats_threshold and hasattr(obj, 'dtype') and np.issubdtype(obj.dtype, np.number):
                data = obj[()]  # load into memory for small datasets
                flat = np.array(data).ravel()
                entry['min'] = float(np.nanmin(flat))
                entry['max'] = float(np.nanmax(flat))
                entry['mean'] = float(np.nanmean(flat))
                entry['std'] = float(np.nanstd(flat))
                if np.isnan(flat).any():
                    entry['nan_count'] = int(np.isnan(flat).sum())
        summary.append(entry)

    h5f.visititems(visit)
    return summary


def human_report(meta: Dict[str, Any], json_mode: bool):
    if json_mode:
        print(json.dumps(meta, indent=2))
        return
    print(f"MAT file: {meta['path']}")
    print(f"Size: {meta['size_bytes']} bytes")
    print(f"Detected type: {'HDF5 (v7.3)' if meta['hdf5'] else 'Classic MAT'}")
    if 'header' in meta and meta['header']:
        header_str = meta['header'].replace('\n', ' ')
        print(f"Header: {header_str[:120]}{'…' if len(header_str) > 120 else ''}")
    print("Variables:")
    for v in meta['variables']:
        name = v.get('name')
        if name in ('__header__', '__version__', '__globals__'):
            continue
        parts = [f"- {name}"]
        if 'shape' in v:
            parts.append(f"shape={v['shape']}")
        if 'dtype' in v:
            parts.append(f"dtype={v['dtype']}")
        if 'size' in v:
            parts.append(f"size={v['size']}")
        if 'type' in v and 'dtype' not in v:
            parts.append(f"type={v['type']}")
        stats_keys = ['min', 'max', 'mean', 'std', 'nan_count']
        stats_present = any(k in v for k in stats_keys)
        if stats_present:
            stat_parts = []
            for k in stats_keys:
                if k in v:
                    stat_parts.append(f"{k}={v[k]}")
            parts.append('[' + ', '.join(stat_parts) + ']')
        print('  ' + '; '.join(parts))

        # For MATLAB structs, print field summary
        if v.get('type') == 'mat_struct' and 'fields' in v:
            for f in v['fields']:
                fparts = [f"    .{f.get('name')}"]
                if 'shape' in f:
                    fparts.append(f"shape={f['shape']}")
                if 'dtype' in f:
                    fparts.append(f"dtype={f['dtype']}")
                if 'size' in f:
                    fparts.append(f"size={f['size']}")
                if 'type' in f:
                    fparts.append(f"type={f['type']}")
                print('  ' + '; '.join(fparts))
                # Nested subfields (for nested structs)
                if 'subfields' in f:
                    for sf in f['subfields']:
                        sfparts = [f"        .{sf.get('name')}"]
                        if 'shape' in sf:
                            sfparts.append(f"shape={sf['shape']}")
                        if 'dtype' in sf:
                            sfparts.append(f"dtype={sf['dtype']}")
                        if 'size' in sf:
                            sfparts.append(f"size={sf['size']}")
                        if 'type' in sf:
                            sfparts.append(f"type={sf['type']}")
                        print('  ' + '; '.join(sfparts))


def build_metadata(path: str, args) -> Dict[str, Any]:
    meta: Dict[str, Any] = {'path': path}
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    meta['size_bytes'] = os.path.getsize(path)
    hdf5 = is_hdf5(path)
    meta['hdf5'] = hdf5
    try:
        data = load_mat(path)
    except Exception as e:
        raise RuntimeError(f"Failed to load MAT file: {e}")
    variables = []
    if hdf5 and isinstance(data, dict) and '__hdf5__' in data:
        h5f = data['__hdf5__']
        try:
            variables.extend(summarize_hdf5(h5f, args.stats_threshold, args.max_items, not args.no_stats))
        finally:
            h5f.close()
    else:
        for name, val in data.items():
            variables.append(summarize_variable(name, val, args.stats_threshold, args.max_items, not args.no_stats))
        header = data.get('__header__')
        if isinstance(header, (bytes, str)):
            meta['header'] = header.decode() if isinstance(header, bytes) else header
    meta['variables'] = sorted(variables, key=lambda x: x.get('name', ''))
    return meta


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Probe a .mat file and print summary info.")
    p.add_argument('path', help='Path to .mat file')
    p.add_argument('--stats-threshold', type=int, default=200000, help='Max number of elements to compute stats on')
    p.add_argument('--max-items', type=int, default=10, help='Preview length for small 1-D arrays')
    p.add_argument('--no-stats', action='store_true', help='Disable numeric statistics')
    p.add_argument('--json', action='store_true', help='Output JSON')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        meta = build_metadata(args.path, args)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    human_report(meta, args.json)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
