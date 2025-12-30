#!/usr/bin/env python3
"""
dat_probe.py

Probe a .dat file. Designed for PhysioNet / WFDB ECG records but provides generic
fallback for arbitrary binary or text .dat files.

Features:
  * Detect WFDB record via .hea header alongside .dat
  * Parse header: number of signals, sampling frequency, number of samples, lead names
  * Optional stats on a window of samples using wfdb (if installed)
  * Generic mode: classify file as text or binary, show first bytes, attempt numeric column preview if text
  * JSON output option

Usage:
  python dat_probe.py path/to/s0489_re.dat

Options:
  --stats-window N    Number of samples to load for stats per signal (default 10000)
  --no-stats          Skip loading signal data (header only)
  --json              Emit JSON instead of human-readable text
  --columns-limit K   Max columns to show for text preview (default 12)
  --lines-preview L   Lines to preview for text file (default 5)
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from typing import Any, Dict, List

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    np = None

DEF_STATS_WINDOW = 10000


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Probe a .dat file (WFDB or generic).")
    p.add_argument('path', help='Path to .dat file')
    p.add_argument('--stats-window', type=int, default=DEF_STATS_WINDOW, help='Samples to load per signal for stats')
    p.add_argument('--no-stats', action='store_true', help='Skip loading signal data for stats')
    p.add_argument('--json', action='store_true', help='Output JSON metadata')
    p.add_argument('--columns-limit', type=int, default=12, help='Max columns to display in text preview')
    p.add_argument('--lines-preview', type=int, default=5, help='Number of lines to preview for text files')
    return p.parse_args(argv)


def find_header(dat_path: str) -> str | None:
    base = os.path.splitext(dat_path)[0]  # remove .dat
    hea = base + '.hea'
    return hea if os.path.isfile(hea) else None


def parse_wfdb_header(header_path: str) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    try:
        with open(header_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if not lines:
            return data
        first = lines[0].split()
        # Format: record nsig fs nsamp (maybe date/time afterwards)
        if len(first) >= 4:
            data['record_name'] = first[0]
            try:
                data['signals'] = int(first[1])
            except ValueError:
                pass
            try:
                data['sampling_frequency'] = float(first[2])
            except ValueError:
                pass
            try:
                data['samples'] = int(first[3])
            except ValueError:
                pass
        # Signal specification lines: file fmt gain bitres zerov level description
        leads: List[str] = []
        for ln in lines[1:]:
            if ln.startswith('#'):
                continue
            parts = ln.split()
            if parts:
                lead = parts[-1]
                if lead not in leads:
                    leads.append(lead)
        if leads:
            data['leads'] = leads
        # Collect comment metadata lines starting with '#'
        comments = [ln[1:].strip() for ln in lines if ln.startswith('#')]
        if comments:
            data['comments'] = comments
    except Exception as e:
        data['header_error'] = str(e)
    return data


def load_wfdb_record(dat_path: str, samples_window: int) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    try:
        import wfdb  # type: ignore
    except Exception as e:
        meta['wfdb_error'] = f'wfdb import failed: {e}'
        return meta
    base = os.path.splitext(dat_path)[0]
    try:
        record = wfdb.rdrecord(base, sampto=samples_window)
    except Exception as e:
        meta['wfdb_error'] = f'Failed to read record: {e}'
        return meta
    # record.p_signal is numpy array shape (N, nsig)
    if hasattr(record, 'p_signal') and np is not None and record.p_signal is not None:
        sig = record.p_signal
        meta['loaded_samples'] = int(sig.shape[0])
        stats = []
        for i in range(sig.shape[1]):
            col = sig[:, i]
            stats.append({
                'lead_index': i,
                'min': float(np.nanmin(col)),
                'max': float(np.nanmax(col)),
                'mean': float(np.nanmean(col)),
                'std': float(np.nanstd(col)),
            })
        meta['signal_stats'] = stats
    if hasattr(record, 'sig_name'):
        meta['sig_name'] = list(record.sig_name)
    if hasattr(record, 'adc_gain'):
        # adc_gain can be numpy array or list-like
        try:
            meta['adc_gain'] = [float(x) for x in record.adc_gain]
        except Exception:
            meta['adc_gain'] = list(record.adc_gain)
    return meta


def classify_file(dat_path: str) -> str:
    # Heuristic: if contains non-text bytes early mark as binary
    try:
        with open(dat_path, 'rb') as f:
            chunk = f.read(2048)
        # If more than 15% of bytes are zero or > 0xF7 treat as binary; also if it contains high-bit bytes
        nontext = 0
        for b in chunk:
            if b == 0 or b > 0xF7:
                nontext += 1
        ratio = nontext / max(1, len(chunk))
        return 'binary' if ratio > 0.15 else 'text'
    except Exception:
        return 'unknown'


def generic_text_preview(dat_path: str, lines_preview: int, columns_limit: int) -> Dict[str, Any]:
    preview: Dict[str, Any] = {}
    try:
        with open(dat_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = []
            for _ in range(lines_preview):
                ln = f.readline()
                if not ln:
                    break
                lines.append(ln.rstrip('\n'))
        preview['lines'] = lines
        # Attempt to parse numeric columns from first nonempty line
        import re
        numeric_rows = []
        for ln in lines:
            if not ln.strip():
                continue
            parts = re.split(r'[;,\s]+', ln.strip())
            nums = []
            for p in parts[:columns_limit]:
                try:
                    nums.append(float(p))
                except ValueError:
                    nums.append(p)
            numeric_rows.append(nums)
        if numeric_rows:
            preview['parsed_rows'] = numeric_rows
    except Exception as e:
        preview['error'] = f'Preview failed: {e}'
    return preview


def build_metadata(path: str, args) -> Dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    meta: Dict[str, Any] = {
        'path': path,
        'size_bytes': os.path.getsize(path),
    }
    header_path = find_header(path)
    if header_path:
        meta['wfdb'] = True
        meta['header_path'] = header_path
        meta.update(parse_wfdb_header(header_path))
        if not args.no_stats and meta.get('sampling_frequency') and meta.get('signals'):
            meta.update(load_wfdb_record(path, args.stats_window))
    else:
        meta['wfdb'] = False
        ftype = classify_file(path)
        meta['file_type'] = ftype
        if ftype == 'text':
            meta['text_preview'] = generic_text_preview(path, args.lines_preview, args.columns_limit)
        else:
            # Show first 32 bytes hex
            try:
                with open(path, 'rb') as f:
                    head = f.read(32)
                meta['head_hex'] = head.hex()
            except Exception as e:
                meta['head_error'] = str(e)
    return meta


def human_report(meta: Dict[str, Any]):
    print(f"DAT file: {meta['path']}")
    print(f"Size: {meta['size_bytes']} bytes")
    if meta.get('wfdb'):
        print("Detected format: WFDB/PhysioNet")
        if 'header_path' in meta:
            print(f"Header file: {meta['header_path']}")
        if 'record_name' in meta:
            print(f"Record: {meta['record_name']}; signals={meta.get('signals')} "
                  f"fs={meta.get('sampling_frequency')} samples={meta.get('samples')}")
        if 'leads' in meta:
            print("Leads: " + ', '.join(meta['leads']))
        if 'sig_name' in meta:
            print("WFDB signal names: " + ', '.join(meta['sig_name']))
        if 'adc_gain' in meta:
            gains_str = ', '.join(f"{g:g}" for g in meta['adc_gain'])
            print(f"ADC gains: {gains_str}")
        if 'signal_stats' in meta:
            print("Signal stats (first window):")
            for s in meta['signal_stats']:
                print(f"  Lead#{s['lead_index']}: min={s['min']:.2f} "
                      f"max={s['max']:.2f} mean={s['mean']:.2f} std={s['std']:.2f}")
        if 'comments' in meta:
            print("Header comments:")
            for c in meta['comments']:
                print(f"  # {c}")

        if 'wfdb_error' in meta:
            print(f"WFDB error: {meta['wfdb_error']}")
        if 'header_error' in meta:
            print(f"Header parse error: {meta['header_error']}")
    else:
        print(f"Detected type: {meta.get('file_type','unknown')}")
        if meta.get('file_type') == 'text':
            tp = meta.get('text_preview', {})
            lines = tp.get('lines', [])
            if lines:
                print("Preview lines:")
                for ln in lines:
                    print("  " + ln)
            parsed = tp.get('parsed_rows')
            if parsed:
                print("Parsed rows (first lines):")
                for row in parsed:
                    print("  " + ', '.join(str(x) for x in row))
            if 'error' in tp:
                print(f"Preview error: {tp['error']}")
        else:
            if 'head_hex' in meta:
                print(f"First 32 bytes (hex): {meta['head_hex']}")
            if 'head_error' in meta:
                print(f"Head read error: {meta['head_error']}")


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        meta = build_metadata(args.path, args)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(meta, indent=2))
    else:
        human_report(meta)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
