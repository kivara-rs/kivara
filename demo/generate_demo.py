#!/usr/bin/env python3
"""Generate a deterministic Kivara demo corpus and runnable command scripts.

No third-party dependencies, no network, no API keys: the demo uses the
deterministic ``hashing`` embedder and Kivara's offline extractive answer
mode so it reproduces identically on every machine.

Usage
-----
    python demo/generate_demo.py                      # generate corpus + scripts
    python demo/generate_demo.py --run               # also execute the commands
    python demo/generate_demo.py --binary ./target/release/kivara
    python demo/generate_demo.py --clean             # remove generated artifacts

Outputs (all inside --work-dir, default: the repository root)
------------------------------------------------------------
    demo-corpus/          sample Markdown corpus (English + Amharic + code)
    demo.kiv              the single-file bundle produced by --run
    demo/commands.sh      POSIX command script
    demo/commands.ps1     PowerShell command script
    demo/demo.key         Ed25519 demo key (produced by --run)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# Demo corpus. A form feed (\f) in architecture.md deliberately creates a
# second page so exact page/line citations can be shown on camera.
# --------------------------------------------------------------------------- #

CORPUS: dict[str, str] = {
    "README.md": """# Northwind Engineering Handbook

Northwind is a small, fictional event-processing service used to demo Kivara.
This handbook is the entire knowledge base: architecture, reliability, the
public API, legal policy and a short Amharic note.

## How to read this handbook

Every section is a standalone chunk candidate. Kivara's structure-aware
chunker preserves the heading hierarchy, so a search hit tells you not only
which file matched but exactly which section it came from.

## Quick facts

- The service ingests events over HTTP and writes them to an append-only log.
- Retries are governed by a per-tenant **retry budget**.
- All customer data is retained for 90 days unless a legal hold applies.
""",

    "architecture.md": """# Architecture

## Overview

Northwind has three components: the edge collector, the stream processor and
the storage writer. Each component is stateless and horizontally scalable.

The edge collector validates the event envelope, assigns a BLAKE3 content
hash and forwards the event to the stream processor over a bounded channel.
The storage writer batches events into the append-only log.

## Failure isolation

A failure in one tenant's stream must never stall another tenant's stream.
Every tenant gets an independent channel with its own backpressure limit.
\f
## Page two: privacy boundary

This section lives on page two because the source document contains a form
feed. Kivara records page numbers, so a query about **privacy** surfaces a
citation pointing at page 2 rather than page 1.

Privacy reviews are mandatory before any new field is added to the event
envelope. The privacy owner signs off in the governance manifest. No customer
identifier may leave the regional boundary.
""",

    "reliability.md": """# Reliability

## Retry budget

Every tenant receives a retry budget of 20 attempts per minute. When the
budget is exhausted, the collector returns HTTP 429 and stops retrying until
the next window. The budget is deliberately small so a poison event cannot
consume the whole pipeline.

## Backoff

Retries use exponential backoff with full jitter. The base delay is 50 ms and
the maximum delay is 2 seconds. Jitter prevents synchronized retry storms
across tenants after a regional failover.

## Idempotency

Each event carries a deduplication key derived from its BLAKE3 content hash.
The storage writer keeps a rolling 24-hour dedup window. Replaying an event
inside that window is a no-op.
""",

    "api.md": """# Public API

## POST /v1/events

Accepts a single event or a batch of up to 100 events. The response contains
the assigned event ids in request order.

```json
{
  "tenant": "acme",
  "type": "order.created",
  "payload": {"order_id": "A-1001", "total": 42.5}
}
```

## Error codes

| Code | Meaning |
| --- | --- |
| 400 | Malformed envelope |
| 429 | Retry budget exhausted |
| 503 | Storage writer unavailable |

## Rate limits

Rate limits are per tenant, not per API key. A tenant may rotate keys without
resetting its retry budget.
""",

    "legal/data-retention.md": """# Data Retention Policy

## Standard retention

Customer event data is retained for 90 days from ingestion. After that window
the storage writer drops the partition and the dedup index entries.

## Legal hold

A legal hold overrides standard retention. Holds are recorded in the
governance manifest and require an Ed25519 signature from the privacy owner.

## Export

Exports are disabled by default. A traveling bundle policy may set
`allow_export` to true, but `allow_external_apis` stays false for this corpus.
""",

    "i18n/amharic.md": """# የአማርኛ ማስታወሻ

ሰላም ዓለም። ይህ ሰነድ የአማርኛ ፍለጋን ለማሳየት ያገለግላል።

## የፍለጋ ሙከራ

የአማርኛ ጽሑፍ በ FTS5 ሙሉ ጽሑፍ ፍለጋ ውስጥ በትክክል ይመለሳል።
""",
}


@dataclass(frozen=True)
class Step:
    """One demo action. ``args`` is a structured argv template.

    Whole tokens such as ``{bundle}`` are placeholders resolved at render or
    run time; everything else is a literal argument (spaces are fine).
    """

    label: str
    args: tuple[str, ...]
    interactive: bool = False


COMMANDS: tuple[Step, ...] = (
    Step("Create the single-file bundle", ("init", "{bundle}", "--quantize", "int8")),
    Step("Ingest the whole corpus offline",
         ("add", "{bundle}", "{corpus}", "--recursive", "--embedder", "hashing")),
    Step("Inspect the index", ("stats", "{bundle}")),
    Step("Hybrid query with exact citations",
         ("query", "{bundle}", "How does the retry budget work?", "--top-k", "5", "--no-rerank")),
    Step("Diversity reranking with MMR",
         ("query", "{bundle}", "retry budget", "--top-k", "5", "--mmr-lambda", "0.35",
          "--no-rerank")),
    Step("Page-2 privacy citation",
         ("query", "{bundle}", "privacy", "--top-k", "3", "--no-vector", "--no-rerank")),
    Step("Amharic / Ethiopic retrieval",
         ("query", "{bundle}", "የአማርኛ ፍለጋ", "--top-k", "3", "--no-vector", "--no-rerank")),
    Step("Snapshot the clean baseline",
         ("snapshot", "--db", "{bundle}", "before-demo", "--note", "clean baseline")),
    Step("List snapshots", ("snapshots", "{bundle}")),
    Step("Brand / extension compatibility", ("brand",)),
    Step("Generate an Ed25519 keypair", ("keygen", "{work}/demo/demo.key")),
    Step("Sign the bundle manifest", ("sign", "{bundle}", "--key", "{work}/demo/demo.key")),
    Step("Verify the attestation", ("verify", "{bundle}")),
    Step("Seal with ChaCha20-Poly1305",
         ("seal", "{bundle}", "--output", "{work}/demo/demo.sealed", "--fast",
          "--password", "{password}")),
    Step("Unseal back to plaintext",
         ("unseal", "{work}/demo/demo.sealed", "--output", "{work}/demo/demo-restored.kiv",
          "--password", "{password}")),
    Step("REST API smoke test", ("serve", "{bundle}", "--port", "8080", "--token", "demo-token"),
         interactive=True),
    Step("Interactive chat", ("chat", "{bundle}", "--top-k", "5", "--embedder", "hashing"),
         interactive=True),
    Step("Studio UI", ("ui", "{bundle}", "--open"), interactive=True),
)

PLACEHOLDERS = {
    "bundle": "BUNDLE",
    "corpus": "CORPUS",
    "work": "WORK",
    "password": "PASSWORD",
}


def find_binary(explicit: str | None) -> str:
    """Locate a kivara binary without guessing a hardcoded toolchain path."""
    if explicit:
        return explicit
    root = Path(__file__).resolve().parent.parent
    exe = "kivara.exe" if os.name == "nt" else "kivara"
    for candidate in (root / "target" / "release" / exe, root / "target" / "debug" / exe):
        if candidate.is_file():
            return str(candidate)
    return shutil.which("kivara") or "kivara"


def shell_quote(value: str, powershell: bool) -> str:
    """Quote a literal argument for bash or PowerShell."""
    if not value or any(ch.isspace() for ch in value) or any(ch in value for ch in "'\"&|;<>$`\\()*?[]{}#"):
        if powershell:
            return "'" + value.replace("'", "''") + "'"
        return "'" + value.replace("'", "'\\''") + "'"
    return value


def script_value(value: str, powershell: bool) -> str:
    """Render a top-level script variable assignment value."""
    if not powershell:
        # Git Bash on Windows accepts C:/... but not C:\... inside a path.
        value = value.replace("\\", "/")
    if powershell:
        return "'" + value.replace("'", "''") + "'"
    return "'" + value.replace("'", "'\\''") + "'"


def render_arg(token: str, powershell: bool) -> str:
    """Render one argv token into a script fragment."""
    for key, var in PLACEHOLDERS.items():
        marker = "{" + key + "}"
        if marker in token:
            # Both shells expand "$VAR" inside a double-quoted string.
            replaced = token.replace(marker, '"$' + var + '"')
            if token == marker:
                return '"$' + var + '"'
            # Embedded placeholder (e.g. {work}/demo/demo.key) — wrap whole token.
            return '"' + replaced.replace('"', '') + '"'
    return shell_quote(token, powershell)


def render_script(args: argparse.Namespace, binary: str, powershell: bool) -> list[str]:
    work = str(args.work_dir.resolve())
    lines: list[str] = []
    if powershell:
        lines += [
            "# Generated by demo/generate_demo.py — Kivara offline demo.",
            "$ErrorActionPreference = 'Stop'",
            f"$KIVARA = {script_value(binary, True)}",
            f"$BUNDLE = {script_value(str((args.work_dir / args.bundle).resolve()), True)}",
            f"$CORPUS = {script_value(str((args.work_dir / 'demo-corpus').resolve()), True)}",
            f"$WORK = {script_value(work, True)}",
            f"$PASSWORD = {script_value(args.password, True)}",
            # Pin the deterministic offline embedder for every command.
            "$env:KIVARA_EMBEDDER = 'hashing'",
            "",
        ]
    else:
        lines += [
            "#!/usr/bin/env bash",
            "# Generated by demo/generate_demo.py — Kivara offline demo.",
            "set -euo pipefail",
            f"KIVARA={script_value(binary, False)}",
            f"BUNDLE={script_value(str((args.work_dir / args.bundle).resolve()), False)}",
            f"CORPUS={script_value(str((args.work_dir / 'demo-corpus').resolve()), False)}",
            f"WORK={script_value(work, False)}",
            f"PASSWORD={script_value(args.password, False)}",
            # Pin the deterministic offline embedder for every command.
            "export KIVARA_EMBEDDER=hashing",
            "",
        ]

    for step in COMMANDS:
        rendered = " ".join(render_arg(token, powershell) for token in step.args)
        invocation = ("& $KIVARA " if powershell else "$KIVARA ") + rendered
        if powershell:
            lines.append(f"Write-Host '==> {step.label}' -ForegroundColor Cyan")
        else:
            lines.append(f"printf '\\n==> {step.label}\\n'")
        if step.interactive:
            lines.append(f"# (interactive — run manually) {invocation}")
        else:
            lines.append(invocation)
        lines.append("")
    return lines


def run_values(args: argparse.Namespace) -> dict[str, str]:
    return {
        "bundle": str((args.work_dir / args.bundle).resolve()),
        "corpus": str((args.work_dir / "demo-corpus").resolve()),
        "work": str(args.work_dir.resolve()),
        "password": args.password,
    }


def run_argv(step: Step, values: dict[str, str]) -> list[str]:
    out: list[str] = []
    for token in step.args:
        for key, value in values.items():
            token = token.replace("{" + key + "}", value)
        out.append(token)
    return out


def build_corpus(root: Path) -> int:
    for relative, body in CORPUS.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8", newline="\n")
    return len(CORPUS)


def run_commands(args: argparse.Namespace, binary: str) -> int:
    values = run_values(args)
    env = dict(os.environ)
    env["KIVARA_EMBEDDER"] = "hashing"
    for step in COMMANDS:
        if step.interactive:
            print(f"  skip (interactive): {step.label}")
            continue
        parts = [binary] + run_argv(step, values)
        print(f"  ==> {step.label}")
        try:
            result = subprocess.run(parts, cwd=str(args.work_dir.resolve()), check=False, env=env)
        except OSError as exc:
            print(f"  failed to launch kivara: {exc}", file=sys.stderr)
            return 1
        if result.returncode != 0:
            print(f"  command failed (exit {result.returncode}): {' '.join(parts)}", file=sys.stderr)
            return result.returncode
    return 0


def clean(args: argparse.Namespace) -> None:
    targets = [
        args.work_dir / "demo-corpus",
        args.work_dir / args.bundle,
        args.work_dir / (args.bundle + "-wal"),
        args.work_dir / (args.bundle + "-shm"),
        args.work_dir / "demo" / "demo.key",
        args.work_dir / "demo" / "demo.sealed",
        args.work_dir / "demo" / "demo-restored.kiv",
        args.work_dir / "demo" / "commands.sh",
        args.work_dir / "demo" / "commands.ps1",
    ]
    for target in targets:
        if target.is_dir():
            shutil.rmtree(target)
            print(f"  removed dir  {target}")
        elif target.exists():
            target.unlink()
            print(f"  removed file {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="repository root used for generated artifacts (default: parent of demo/)")
    parser.add_argument("--bundle", default="demo.kiv", help="demo bundle filename")
    parser.add_argument("--binary", default=None, help="path to the kivara executable")
    parser.add_argument("--password", default="demo-password", help="password used by seal / unseal")
    parser.add_argument("--run", action="store_true", help="execute the non-interactive commands")
    parser.add_argument("--clean", action="store_true", help="remove generated artifacts and exit")
    args = parser.parse_args()

    if args.clean:
        clean(args)
        return 0

    binary = find_binary(args.binary)
    files = build_corpus(args.work_dir / "demo-corpus")
    sh_path = args.work_dir / "demo" / "commands.sh"
    ps_path = args.work_dir / "demo" / "commands.ps1"
    sh_path.write_text("\n".join(render_script(args, binary, powershell=False)) + "\n",
                       encoding="utf-8", newline="\n")
    # Windows PowerShell 5.1 decodes BOM-less UTF-8 as ANSI; a BOM keeps the
    # Amharic demo query and the em dash intact.
    ps_path.write_text("\n".join(render_script(args, binary, powershell=True)) + "\n",
                       encoding="utf-8-sig", newline="\n")

    print("Kivara demo generator")
    print(f"  binary : {binary}")
    print(f"  corpus : {files} files in {args.work_dir / 'demo-corpus'}")
    print(f"  script : {sh_path}")
    print(f"           {ps_path}")
    print(f"  bundle : {args.work_dir / args.bundle} (created by --run)")

    if args.run:
        print("  running offline demo sequence...")
        return run_commands(args, binary)
    print("  run with --run to execute, or feed demo/commands.ps1 to your recorder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
