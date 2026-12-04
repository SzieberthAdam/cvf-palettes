"""Writes the Claude Code conversations of this project as Markdown, a file a session and a day: claude/YYYY-MM-DD-NNN-adam.md (the day in
UTC, NNN the number of the conversation in three digits, from 001).  Taken over from pixelglyphlib's claude/export.py (Ádám, 2026-11-07),
which came from scorch-port, pinball-port and dsmarine-online; it also brings each message to the Markdown protocol of Ádám's global instructions
(one sentence a line, blank lines around headings and lists).

The numbers are kept in claude/sessions.txt, a line a conversation: `NNN <session id> [<folder in ~/.claude/projects>] [fork:<session id>]`,
or `- <session id>` for a session left out; a line starting with # is a note.  A session started from another one (fork:) holds a copy
of that one's messages up to the fork: only its own messages are written.  A session of this folder not listed yet gets the next
number (in the order of the first message), so a number never changes once given.  A session from another folder is read only when
its line names that folder.
Only what the person and Claude wrote goes in: no tool calls and results, no hidden reasoning, no system reminders.
A message the person typed while Claude was working is stored by Claude Code as a queue entry, not as a message: those are read too
(once: a queued message that arrives later as a message of its own is not repeated).  The messages of the sub-agents and the notices
of the harness are left out.
Where the sessions are not on this machine, their files are left as they are.
Run by hand: python -I claude/export.py
"""
import html
import json
import pathlib
import re
import sys
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
NAME = "cvf-palettes"                                                                     # (the project; its local folder may have another name)
PROJECTS = pathlib.Path.home() / ".claude" / "projects"
SESSIONS = PROJECTS / re.sub(r"[^A-Za-z0-9]", "-", str(REPO))
NUMBERS = HERE / "sessions.txt"

REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)
TAGS = re.compile(r"</?(?:pasted_content|command-name|command-message|command-args|local-command-stdout|local-command-caveat)[^>]*>")
HARNESS = ("<task-notification", "<agent-message", "[SYSTEM NOTIFICATION")                # (what the harness or a sub-agent wrote, not the person)
WRAPPED = ("<wake ", "<project_claude_message", "<relay ")                                # (a message relayed by the desktop app's coordinator)
OTHERS = ("<side-sessions-event", "<cross-session-message")                                # (notes of the app or of another session)
SAME_MESSAGE = 600                                                                        # seconds: a queued message and the message of the same text that it became


def text_of(content):
    """The text of a message: a string, or the text blocks of a list (no tool calls or results, no thinking)."""
    if isinstance(content, str):
        return content
    return "\n\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def clean(text):
    return TAGS.sub("", REMINDER.sub("", text)).strip()


def human_words(text):
    """What the person wrote, inside a relayed message: <message from="human">…</message> or <cited author="user">…</cited>; the
    coordinator's own notes are left out."""
    found = re.findall(r'<message\b[^>]*\bfrom="human"[^>]*>(.*?)</message>', text, re.S)
    found += re.findall(r'<cited\b[^>]*\bauthor="user"[^>]*>(.*?)</cited>', text, re.S)
    return [t for t in (html.unescape(f.strip()).strip() for f in found) if t]


def moment(stamp):
    try:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0


def person(text, relayed):
    """A message in the person's turn -> [(kind, text)]: what the person wrote, a note, or nothing (what the harness, the app or
    another session wrote).  relayed: the texts already taken from relayed messages."""
    if text.startswith(HARNESS + OTHERS) or any(h in text[:300] for h in HARNESS):
        return []
    if text.startswith(WRAPPED):                                                     # (Claude's desktop thread of 2026-10: the person's words inside)
        out = []
        for said in human_words(text):
            if said not in relayed:                                                  # (the coordinator cites earlier messages again)
                relayed.add(said)
                out.append(("user", said))
        return out
    if text.startswith("Task (from the session that started this one)"):
        return [("note", "*This session was started from another one to carry on its work (the brief it was given is not reproduced).*")]
    text = re.sub(r"^<artifact-content-authored-by-others/>\s*(The summarized conversation included[^\n]*\n)?", "", text)
    if text.startswith("This session is being continued from a previous conversation"):
        return [("note", "*The earlier part of the conversation was summarised here to make room (the summary is not reproduced).*")]
    if text.startswith("[Request interrupted by user"):
        return [("note", "*[Request interrupted by the user]*")]
    return [("user", text)]


def read(path):
    """-> (rows [(kind, UTC time, text)], tool calls per day {day: {tool call id}})."""
    rows, tools, queued, relayed = [], {}, [], set()
    for line in path.open(encoding="utf-8"):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        kind, stamp = d.get("type"), d.get("timestamp", "")
        if kind == "queue-operation" and d.get("operation") == "enqueue":
            for k, text in person(clean(d.get("content") or ""), relayed):
                if k == "user":
                    queued.append((stamp, text))
            continue
        if kind not in ("user", "assistant") or d.get("isSidechain"):
            continue
        content = (d.get("message") or {}).get("content")
        if kind == "assistant" and isinstance(content, list):
            tools.setdefault(stamp[:10], set()).update(
                b.get("id") or f"{stamp}#{i}" for i, b in enumerate(content) if isinstance(b, dict) and b.get("type") == "tool_use")
        text = clean(text_of(content or ""))
        if not text or (kind == "assistant" and text == "No response requested."):
            continue
        if kind == "user":
            if d.get("isMeta") or (d.get("origin") or {}).get("kind") not in (None, "human"):     # (a message the harness wrote, not the person)
                continue
            rows += [(k, stamp, t) for k, t in person(text, relayed)]
            continue
        rows.append((kind, stamp, text))
    known = [(moment(s), t) for k, s, t in rows if k == "user"]
    for stamp, text in queued:                                                       # (what the person typed while Claude was working)
        if not any(t == text and abs(m - moment(stamp)) < SAME_MESSAGE for m, t in known):
            rows.append(("user", stamp, text))
            known.append((moment(stamp), text))
    rows.sort(key=lambda row: row[1])
    rows = [row for i, row in enumerate(rows) if row not in rows[:i][-12:]]        # (a resumed session holds a copy of the messages before it: the same message once)
    return rows, tools


# ---- the Markdown protocol (Ádám's global instructions): one sentence a line, blank lines around headings and lists

ABBR = ("pl", "kb", "ill", "stb", "v1", "vs", "e.g", "i.e", "Fig", "no", "max", "min", "ld", "Ld")


def split_sentences(par):
    """A line break only after . ? ! followed by a space and an upper-case letter, a digit, ** or `, not after a known abbreviation."""
    parts, start = [], 0
    for m in re.finditer(r"([.?!])\s+(?=[A-ZÁÉÍÓÖŐÚÜŰ0-9`*\"„(])", par):
        word = re.search(r"(\S+)$", par[start:m.start()])
        w = word.group(1) if word else ""
        if w.rstrip(".").split("(")[-1] in ABBR or re.fullmatch(r"\d+", w):
            continue
        parts.append(par[start:m.end(1)].strip())
        start = m.end()
    parts.append(par[start:].strip())
    return "\n".join(p for p in parts if p)


def protocol(text):
    res, in_code = [], False
    for ln in text.split("\n"):
        if ln.strip().startswith("```"):
            in_code = not in_code
            res.append(ln)
            continue
        if in_code or ln.lstrip().startswith("|") or not ln.strip():
            res.append(ln)
            continue
        m = re.match(r"^(\s*(?:[-*•]|\d+\.)\s+|#+\s+)?(.*)$", ln)
        lead, body = m.group(1) or "", m.group(2)
        if lead.startswith("#"):
            res.append(ln)
            continue
        indent = " " * len(lead) if lead else re.match(r"^\s*", ln).group(0)
        sent = split_sentences(body).split("\n")
        res.append(lead + sent[0])
        res += [indent + s for s in sent[1:]]
    fixed, in_code = [], False
    for ln in res:
        if ln.strip().startswith("```"):
            in_code = not in_code
        is_list = bool(re.match(r"^\s*([-*•]|\d+\.)\s", ln))
        is_head = ln.startswith("#") and not in_code
        is_tab = ln.lstrip().startswith("|")
        prev = fixed[-1] if fixed else ""
        prev_list = bool(re.match(r"^\s*([-*•]|\d+\.)\s", prev)) or (prev.startswith(" ") and bool(prev.strip()))
        prev_tab = prev.lstrip().startswith("|")
        if fixed and prev.strip() and not in_code:
            if is_head or prev.startswith("#"):
                fixed.append("")
            elif is_list and not prev_list:
                fixed.append("")
            elif not is_list and not ln.startswith(" ") and prev_list and ln.strip():
                fixed.append("")
            elif is_tab and not prev_tab:
                fixed.append("")
            elif prev_tab and not is_tab and ln.strip():
                fixed.append("")
        fixed.append(ln)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(fixed)).strip()


def numbers(sessions):
    """{session id: (number or None, folder)}, from claude/sessions.txt; the sessions of this folder not in it get the next numbers."""
    given = {}
    if NUMBERS.exists():
        for line in NUMBERS.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and (parts[0] == "-" or parts[0].isdigit()):
                folder = next((x for x in parts[2:] if not x.startswith("fork:")), None)
                given[parts[1]] = (None if parts[0] == "-" else int(parts[0]), folder)
    new = sorted((first, sid) for sid, first in sessions.items() if sid not in given)
    if new:
        n = max([v for v, _ in given.values() if v] + [0])
        with NUMBERS.open("a", encoding="utf-8", newline="\n") as f:
            for _, sid in new:
                n += 1
                given[sid] = (n, None)
                f.write(f"{n:03d} {sid}\n")
    return given


def main():
    paths = {p.stem: p for p in sorted(SESSIONS.glob("*.jsonl"))} if SESSIONS.is_dir() else {}
    forks = {}
    if NUMBERS.exists():                                                             # (the sessions of other folders that sessions.txt names)
        for line in NUMBERS.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            for x in parts[2:]:
                if parts[0].isdigit() and not x.startswith("fork:") and (PROJECTS / x / f"{parts[1]}.jsonl").exists():
                    paths[parts[1]] = PROJECTS / x / f"{parts[1]}.jsonl"
                if x.startswith("fork:"):
                    forks[parts[1]] = x[5:]
    read_ = {sid: read(path) for sid, path in paths.items()}
    for sid, parent in forks.items():                                                # (a fork: without the parent's messages)
        if sid in read_ and parent in read_:
            seen = set(read_[parent][0])
            parent_tools = set().union(*read_[parent][1].values())                    # (the copied tool calls keep their ids)
            own_tools = {day: ids - parent_tools for day, ids in read_[sid][1].items()}
            read_[sid] = ([row for row in read_[sid][0] if row not in seen], {d: i for d, i in own_tools.items() if i})
    read_ = {sid: rt for sid, rt in read_.items() if rt[0]}
    if not read_:
        print("no Claude Code sessions for this folder: nothing exported")
        return
    given = numbers({sid: rows[0][1] for sid, (rows, _) in read_.items() if paths[sid].parent == SESSIONS})
    written = files_ = messages = calls = 0
    for sid, (rows, tools) in read_.items():
        n = (given.get(sid) or (None, None))[0]
        if n is None:
            continue
        days = {}
        for row in rows:
            days.setdefault(row[1][:10], []).append(row)
        for day, items in days.items():
            out = [
                f"# {NAME}: the Claude Code conversation (adam), {day}, conversation {n:03d}",
                "",
                f"Exported from the session `{sid}`.",
                f"Only what the person and Claude wrote is here: the {len(tools.get(day, ()))} tool calls of the day (commands, file reads and edits, searches) and their results, the hidden reasoning and the system reminders are left out.",
                "",
                "---",
                "",
            ]
            for kind, stamp, text in items:
                if kind == "note":
                    out += [text, ""]
                    continue
                out += [f"### {'Ádám' if kind == 'user' else 'Claude'}" + (f" · {stamp[11:16]} UTC" if stamp else ""), "", protocol(text), ""]
            target, body = HERE / f"{day}-{n:03d}-adam.md", "\n".join(out).replace("\r\n", "\n").rstrip("\n") + "\n"
            if not target.exists() or target.read_bytes().decode("utf-8").replace("\r\n", "\n") != body:
                target.write_bytes(body.encode("utf-8"))
                written += 1
            files_ += 1
        messages += len(rows)
        calls += sum(len(ids) for ids in tools.values())
    print(f"{files_} files in {HERE.name}/ ({written} written): {messages} messages, {calls} tool calls")


if __name__ == "__main__":
    sys.exit(main())
