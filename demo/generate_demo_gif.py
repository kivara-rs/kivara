#!/usr/bin/env python3
"""Generate ``assets/demo.gif`` from a real Kivara CLI + Studio UI session.

Everything on screen is real: the CLI text is captured stdout from the release
binary, and the Studio frames are Playwright screenshots of a live ``kivara ui``
server backed by a temporary ``.kiv`` bundle. ``Pillow`` only composes those
real frames, draws the terminal-style window, and quantizes the final GIF.

Requirements
------------
    pip install Pillow playwright
    a local Chrome or Edge installation (Playwright uses it via executable_path)
    cargo build --release -p kivara-cli

Usage
-----
    python demo/generate_demo_gif.py
    python demo/generate_demo_gif.py --binary ./target/release/kivara.exe
    python demo/generate_demo_gif.py --keep      # keep temp corpus/screenshots
    python demo/generate_demo_gif.py --work-dir /tmp/kivara-demo

All generated ``.kiv`` files, corpus files and screenshots live in a temporary
directory and are removed on exit unless ``--keep`` is given. The only file
written inside the repository is ``assets/demo.gif``.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Reuse the offline demo corpus definition (English + Amharic + code samples).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_demo import CORPUS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT = 1000, 560
SUPERSAMPLE = 2  # Playwright device_scale_factor; screenshots are 2500x1400
VIEW_W, VIEW_H = 1250, 700  # CSS viewport; uniform 0.8 downscale to 1000x560
MAX_BYTES = 4_500_000

FONT_CANDIDATES = (
    r"C:\Windows\Fonts\CascadiaMono.ttf",
    r"C:\Windows\Fonts\consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)
BROWSER_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
)

BG = (11, 16, 23)
GREEN = (126, 231, 135)
CYAN = (125, 211, 252)
TEXT = (201, 212, 227)
DIM = (139, 152, 169)
AMBER = (242, 204, 96)
WHITE = (227, 237, 247)


def find_binary(explicit: str | None) -> str:
    if explicit:
        return explicit
    exe = "kivara.exe" if os.name == "nt" else "kivara"
    for candidate in (ROOT / "target" / "release" / exe, ROOT / "target" / "debug" / exe):
        if candidate.is_file():
            return str(candidate)
    return shutil.which("kivara") or "kivara"


def find_font() -> str:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    raise RuntimeError("no monospace font found; install Cascadia Mono or Consolas")


def find_browser() -> str:
    for candidate in BROWSER_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    raise RuntimeError("no Chrome/Edge executable found; install Playwright browsers instead")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def build_corpus(work: Path) -> Path:
    """Materialize the mini-corpus, including the real repository README."""
    corpus = work / "corpus"
    for relative, body in CORPUS.items():
        target = corpus / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8", newline="\n")
    shutil.copy2(ROOT / "README.md", corpus / "README.md")
    return corpus


def run_cli(binary: str, work: Path) -> dict[str, str]:
    """Run the real init/add/query commands with relative paths for clean output."""
    env = dict(os.environ)
    env["KIVARA_EMBEDDER"] = "hashing"
    commands = {
        "init": ["init", "demo.kiv"],
        "add": ["add", "demo.kiv", "corpus", "--recursive", "--embedder", "hashing"],
        "query": ["query", "demo.kiv", "How does the retry budget work?", "--top-k", "3", "--no-rerank"],
        "amharic": ["query", "demo.kiv", "የአማርኛ ፍለጋ", "--top-k", "2", "--no-vector", "--no-rerank"],
    }
    outputs: dict[str, str] = {}
    for name, args in commands.items():
        result = subprocess.run(
            [binary, *args], cwd=str(work), env=env, capture_output=True,
            text=True, encoding="utf-8", errors="replace", check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(f"kivara {name} failed (exit {result.returncode}): {result.stderr}")
        outputs[name] = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout).strip()
    return outputs


def lines(output: str, prefixes: tuple[str, ...] | None = None) -> list[str]:
    wanted = [line.rstrip() for line in output.splitlines() if line.strip()]
    if prefixes:
        wanted = [line for line in wanted if line.startswith(prefixes)]
    return wanted


# --------------------------------------------------------------------------- #
# Frame 1: real CLI output drawn as a crisp terminal window.
# --------------------------------------------------------------------------- #

def terminal_frame(outputs: dict[str, str], font_path: str) -> Image.Image:
    scale = 2
    canvas = Image.new("RGB", (WIDTH * scale, HEIGHT * scale), BG)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(font_path, 14 * scale)
    small = ImageFont.truetype(font_path, 12 * scale)
    bar = 72
    draw.rectangle((0, 0, WIDTH * scale, bar), fill=(18, 25, 35))
    draw.line((0, bar, WIDTH * scale, bar), fill=(36, 48, 64), width=2)
    for i, color in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        x = 40 + i * 34
        draw.ellipse((x, 28, x + 18, 46), fill=color)
    draw.text((WIDTH * scale / 2, 18), "kivara — bash", font=small, fill=DIM, anchor="ma")

    init = lines(outputs["init"])
    add = lines(outputs["add"])
    query = lines(outputs["query"])
    amharic = lines(outputs["amharic"])
    add_files = [line for line in add if line.startswith("+ ")]
    show_files = [line for line in add_files if "README.md" in line or "amharic.md" in line or "reliability.md" in line]
    citations = [line for line in query if line.startswith("#")]

    entries: list[list[tuple[str, tuple[int, int, int]]]] = []
    def add_line(segments: list[tuple[str, tuple[int, int, int]]]) -> None:
        entries.append(segments)

    add_line([("$ kivara init demo.kiv", GREEN)])
    add_line([(init[0], DIM)])
    add_line([(init[-2], DIM), ("   ", DIM), (init[-1], DIM)])
    add_line([("", DIM)])
    add_line([("$ kivara add demo.kiv ./corpus --recursive --embedder hashing", GREEN)])
    add_line([(add[0], DIM)])
    for entry in show_files:
        add_line([(entry, TEXT)])
    add_line([(next(line for line in add if "vector index" in line), DIM)])
    add_line([(add[-1], DIM)])
    add_line([("", DIM)])
    add_line([('$ kivara query demo.kiv "How does the retry budget work?" --top-k 3', GREEN)])
    for citation in citations[:3]:
        head, sep, tail = citation.partition(" > ")
        if sep:
            add_line([(head + sep, TEXT), (tail, AMBER)])
        else:
            add_line([(citation, TEXT)])
    # The Amharic sample is proven by the real `+ corpus\i18n\amharic.md` ingest
    # line above and by the Studio documents panel (Ethiopic glyphs are not in
    # the terminal font, so no tofu boxes are drawn here).
    _ = amharic

    x0, y0, step = 56, 108, 48
    for index, segments in enumerate(entries):
        y = y0 + index * step
        if y > HEIGHT * scale - 70:
            break
        x = x0
        for text, color in segments:
            draw.text((x, y), text, font=font, fill=color)
            x += draw.textlength(text, font=font)
    return canvas.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


# --------------------------------------------------------------------------- #
# Frames 2 & 3: real Playwright screenshots of the live Studio UI.
# --------------------------------------------------------------------------- #

def screenshot_frame(page, path: Path) -> Image.Image:
    page.screenshot(path=str(path))
    with Image.open(path) as raw:
        return raw.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def strip_from_raw(path: Path, css_y: int) -> Image.Image:
    """Uniform 0.4 downscale of a full-width 1250x350 CSS region -> 1000x280."""
    with Image.open(path) as raw:
        box = (0, css_y * SUPERSAMPLE, VIEW_W * SUPERSAMPLE, (css_y + 350) * SUPERSAMPLE)
        region = raw.crop(box).convert("RGB")
    return region.resize((WIDTH, 280), Image.Resampling.LANCZOS)


def badge(frame: Image.Image, text: str, font_path: str, corner: str = "tr") -> Image.Image:
    """Small step label so the loop reads in under five seconds."""
    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.truetype(font_path, 13)
    width = int(draw.textlength(text, font=font)) + 26
    y1 = {"tr": 14, "br": HEIGHT - 44, "divider": 266}[corner]
    x1 = WIDTH - 18
    box = (x1 - width, y1, x1, y1 + 30)
    draw.rounded_rectangle(box, radius=8, fill=(14, 20, 29, 226), outline=(61, 82, 105, 255), width=1)
    draw.text((box[0] + 13, y1 + 7), text, font=font, fill=(190, 230, 200))
    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")


def capture_ui(binary: str, work: Path, font_path: str) -> list[Image.Image]:
    from playwright.sync_api import sync_playwright

    env = dict(os.environ)
    env["KIVARA_EMBEDDER"] = "hashing"
    port = free_port()
    proc = subprocess.Popen(
        [binary, "ui", "demo.kiv", "--port", str(port)], cwd=str(work), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    try:
        line = proc.stdout.readline().strip()
        match = re.search(r"http://127\.0\.0\.1:\d+/\?token=[0-9a-f]+", line)
        if not match:
            raise RuntimeError(f"could not read Studio session URL from: {line!r}")
        url = match.group(0)
        for _ in range(60):
            try:
                with urllib.request.urlopen(url, timeout=1) as response:
                    if response.status == 200:
                        break
            except Exception:
                time.sleep(0.15)
        else:
            raise RuntimeError("Studio server did not become ready")

        shots = work / "shots"
        shots.mkdir(exist_ok=True)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=True, executable_path=find_browser(),
                args=["--no-sandbox", "--force-color-profile=srgb"],
            )
            page = browser.new_page(
                viewport={"width": VIEW_W, "height": VIEW_H},
                device_scale_factor=SUPERSAMPLE,
            )
            page.goto(url, wait_until="networkidle")
            try:
                page.wait_for_function(
                    "document.querySelectorAll('#stats .card').length >= 6 && "
                    "document.querySelectorAll('.graph-node').length > 0",
                    timeout=15000,
                )
            except Exception:
                page.reload(wait_until="networkidle")
                page.wait_for_function(
                    "document.querySelectorAll('#stats .card').length >= 6 && "
                    "document.querySelectorAll('.graph-node').length > 0",
                    timeout=15000,
                )

            # Frame 2: real Hybrid (RRF) search over the ingested corpus.
            page.fill("#q", "retry budget")
            page.click("button:has-text('Search')")
            page.wait_for_selector("#results .hit", timeout=20000)
            page.wait_for_timeout(500)
            frame2 = screenshot_frame(page, shots / "studio.png")

            # Frame 3 part A: click a real SVG knowledge-graph node.
            page.locator("#graph").scroll_into_view_if_needed()
            page.wait_for_timeout(300)
            node = page.locator(".graph-node").first
            entity = node.get_attribute("data-entity") or ""
            node.click()
            page.wait_for_function(
                "document.getElementById('q').value !== 'retry budget' && "
                "document.querySelectorAll('#results .hit').length > 0 && "
                "document.querySelectorAll('.graph-node.selected').length === 1",
                timeout=20000,
            )
            page.wait_for_timeout(400)
            # searchEntity() focuses #q, which scrolls back to the results.
            page.screenshot(path=str(shots / "filtered.png"))
            # Scroll back to the graph to capture the selected node in the SVG.
            page.locator("#graph").scroll_into_view_if_needed()
            page.wait_for_timeout(300)
            page.screenshot(path=str(shots / "graph.png"))
            print(f"  clicked graph node: {entity!r}")
            browser.close()

        top = strip_from_raw(shots / "filtered.png", 190)
        bottom = strip_from_raw(shots / "graph.png", 150)
        frame3 = Image.new("RGB", (WIDTH, HEIGHT), BG)
        frame3.paste(top, (0, 0))
        frame3.paste(bottom, (0, 280))
        divider = ImageDraw.Draw(frame3)
        divider.line((0, 279, WIDTH, 279), fill=(61, 82, 105), width=2)
        return [frame2, frame3]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


# --------------------------------------------------------------------------- #
# GIF assembly with one shared palette (no flicker, small file).
# --------------------------------------------------------------------------- #

def write_gif(frames: list[Image.Image], output: Path, duration: int, colors: int) -> None:
    collage = Image.new("RGB", (WIDTH // 2 * len(frames), HEIGHT // 2))
    for index, frame in enumerate(frames):
        collage.paste(frame.resize((WIDTH // 2, HEIGHT // 2), Image.Resampling.LANCZOS),
                      (index * WIDTH // 2, 0))
    palette = collage.quantize(colors=colors, method=Image.Quantize.MEDIANCUT,
                               dither=Image.Dither.NONE)
    quantized = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    output.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(
        output, save_all=True, append_images=quantized[1:],
        duration=duration, loop=0, optimize=True, disposal=2,
    )
    size = output.stat().st_size
    print(f"  GIF: {output} ({WIDTH}x{HEIGHT}, {len(frames)} frames x {duration} ms, {size:,} bytes)")
    if size >= MAX_BYTES:
        raise RuntimeError(f"GIF is {size:,} bytes, must stay under {MAX_BYTES:,} bytes")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", default=None, help="path to the kivara executable")
    parser.add_argument("--output", type=Path, default=ROOT / "assets" / "demo.gif")
    parser.add_argument("--work-dir", type=Path, default=None, help="explicit temp work dir")
    parser.add_argument("--keep", action="store_true", help="keep temp corpus and screenshots")
    parser.add_argument("--duration", type=int, default=1500, help="per-frame duration in ms")
    parser.add_argument("--colors", type=int, default=160, help="shared GIF palette size")
    args = parser.parse_args()

    binary = find_binary(args.binary)
    font_path = find_font()
    work = args.work_dir or Path(tempfile.mkdtemp(prefix="kivara-gif-"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"Kivara demo GIF generator\n  binary: {binary}\n  work:   {work}")
    try:
        build_corpus(work)
        outputs = run_cli(binary, work)
        frame1 = terminal_frame(outputs, font_path)
        frame2, frame3 = capture_ui(binary, work, font_path)
        frames = [
            badge(frame1, "01  CLI · ingest + citations", font_path),
            badge(frame2, "02  STUDIO · Hybrid (RRF)", font_path),
            badge(frame3, "03  GRAPH · click → live filter", font_path, corner="divider"),
        ]
        if args.keep:
            for index, frame in enumerate(frames, 1):
                frame.save(work / f"frame{index}.png")
        write_gif(frames, args.output, args.duration, args.colors)
        return 0
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
            print("  temp corpus, .kiv bundle and screenshots removed")


if __name__ == "__main__":
    raise SystemExit(main())
