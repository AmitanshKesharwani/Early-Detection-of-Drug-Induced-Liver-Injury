import pathlib, sys, json, re

def analyze_file(path):
    p = pathlib.Path(path)
    raw = p.read_bytes()
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        text = raw.decode('utf-8', errors='replace')
    non_ascii = [(i, b, hex(b), chr(b) if b < 256 else '?') for i, b in enumerate(raw) if b > 127]
    # find fused word 'pickedthe'
    fused_hits = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if 'pickedthe' in line:
            fused_hits.append((lineno, line))
    return {
        'non_ascii_count': len(non_ascii),
        'non_ascii': non_ascii,
        'fused_hits': fused_hits,
    }

files = [r'd:\\projects\\DILI\\DECISIONS.md', r'd:\\projects\\DILI\\data\\processed\\README.md']
results = {f: analyze_file(f) for f in files}
print(json.dumps(results, ensure_ascii=False, indent=2))
