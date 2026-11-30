import pathlib, json, re, codecs, sys
files = [
    r'd:\\projects\\DILI\\PLAN.md',
    r'd:\\projects\\DILI\\DECISIONS.md',
    r'd:\\projects\\DILI\\AGENTS.md',
    r'd:\\projects\\DILI\\README.md',
    r'd:\\projects\\DILI\\data\\processed\\README.md',
]
mojibake_patterns = ["â€", "Ã", "Â", "ï¿½"]
result = {}
for f in files:
    p = pathlib.Path(f)
    raw = p.read_bytes()
    try:
        text = raw.decode('utf-8')
        utf8_ok = True
        bom = raw.startswith(codecs.BOM_UTF8)
    except UnicodeDecodeError:
        text = ''
        utf8_ok = False
        bom = False
    non_ascii = sum(1 for b in raw if b > 127)
    mojibake_lines = []
    fused_lines = []
    if utf8_ok:
        lines = text.splitlines()
        for i, line in enumerate(lines, 1):
            if any(pat in line for pat in mojibake_patterns):
                mojibake_lines.append((i, line))
        if 'DECISIONS.md' in f:
            for i, line in enumerate(lines, 1):
                if re.search(r"[a-z]{2,}[A-Z][a-z]+", line):
                    fused_lines.append((i, line))
                if re.search(r"[a-z]{5,}[a-z]{5,}", line) and ' ' not in line and len(line.split())==1:
                    fused_lines.append((i, line))
    result[f] = {
        'utf8_ok': utf8_ok,
        'bom': bom,
        'non_ascii_count': non_ascii,
        'mojibake_lines': mojibake_lines,
        'fused_lines': fused_lines,
    }
print(json.dumps(result, ensure_ascii=False, indent=2))
