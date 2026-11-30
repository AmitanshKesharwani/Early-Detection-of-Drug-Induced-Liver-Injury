import pathlib, re, sys

def edit_agents():
    path = pathlib.Path(r"d:\\projects\\DILI\\AGENTS.md")
    text = path.read_text(encoding='utf-8')
    # Find the Habits section and insert new rule after line 29 (existing rule line)
    lines = text.splitlines()
    # locate the line that matches the existing rule (line starting with "- Edit text files only with the editor tool")
    target_idx = None
    for i, line in enumerate(lines):
        if line.strip().startswith('- Edit text files only with the editor tool'):
            target_idx = i
            break
    if target_idx is None:
        print('Target line not found in AGENTS.md', file=sys.stderr)
        return
    new_rule = "- Edit text files only with the editor tool or with Python open(..., encoding='utf-8'). Never use PowerShell Get-Content/Set-Content to rewrite files."
    # Insert after the target line
    lines.insert(target_idx+1, new_rule)
    new_text = "\n".join(lines) + "\n"
    path.write_text(new_text, encoding='utf-8', newline='\n')

def edit_decisions():
    path = pathlib.Path(r"d:\\projects\\DILI\\DECISIONS.md")
    text = path.read_text(encoding='utf-8')
    # Replace the specific sentence about Pyrantel
    old_sentence = "Previously, the heavy-atom rule picked pamoic acid (`C23H16O6`, 29 heavy atoms) over pyrantel because pamoic acid has more heavy atoms than pyrantel."
    new_sentence = "The heavy‑atom rule picked pamoic acid because it has more heavy atoms than pyrantel."
    if old_sentence not in text:
        print('Old sentence not found in DECISIONS.md', file=sys.stderr)
        return
    new_text = text.replace(old_sentence, new_sentence)
    path.write_text(new_text, encoding='utf-8', newline='\n')

if __name__ == '__main__':
    edit_agents()
    edit_decisions()
    print('Edits applied')
