"""Record the demo video, GIF and screenshots in docs/.

Needs: pip install playwright && playwright install chromium, plus ffmpeg on PATH.
Start the app first (no API key needed, it runs in offline mode):
    streamlit run app.py --server.port 8601 --server.headless true
Then:
    python scripts/record_demo.py [--url http://localhost:8601]
"""
from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
import tempfile
from pathlib import Path

from playwright.async_api import Page, async_playwright

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SHOTS = DOCS / "screenshots"
W, H = 1280, 800

# Fake cursor, caption bar and highlight helpers injected into every page.
OVERLAY_JS = """
(() => {
  const ready = () => {
    if (document.getElementById('demo-cursor')) return;
    const c = document.createElement('div');
    c.id = 'demo-cursor';
    c.style.cssText = 'position:fixed;z-index:2147483647;width:22px;height:22px;margin:-11px 0 0 -11px;' +
      'border-radius:50%;background:rgba(220,38,38,.35);border:2px solid rgba(185,28,28,.9);' +
      'pointer-events:none;left:-50px;top:-50px;transition:transform .12s';
    document.body.appendChild(c);
    document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
    document.addEventListener('mousedown', () => c.style.transform = 'scale(.6)', true);
    document.addEventListener('mouseup', () => c.style.transform = 'scale(1)', true);
    const cap = document.createElement('div');
    cap.id = 'demo-caption';
    cap.style.cssText = 'position:fixed;z-index:2147483646;left:50%;bottom:22px;transform:translateX(-50%);' +
      'max-width:1000px;padding:12px 22px;border-radius:12px;background:rgba(17,24,39,.92);color:#fff;' +
      'font:600 19px/1.35 system-ui,sans-serif;text-align:center;box-shadow:0 8px 24px rgba(0,0,0,.25);' +
      'opacity:0;transition:opacity .35s;pointer-events:none';
    document.body.appendChild(cap);
  };
  if (document.body) ready(); else document.addEventListener('DOMContentLoaded', ready);
  window.__caption = (t) => { const el = document.getElementById('demo-caption'); if (!el) return;
    if (!t) { el.style.opacity = 0; return; } el.innerHTML = t; el.style.opacity = 1; };
  window.__scroller = () => {
    const picks = ['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]', 'section.main'];
    for (const s of picks) { const el = document.querySelector(s);
      if (el && el.scrollHeight > el.clientHeight + 5) return el; }
    return document.scrollingElement;
  };
  window.__smoothScrollTo = (y, ms) => new Promise(res => {
    const el = window.__scroller(); const start = el.scrollTop;
    const end = Math.max(0, Math.min(y, el.scrollHeight - el.clientHeight)); const t0 = performance.now();
    const step = now => { const p = Math.min(1, (now - t0) / ms); const e = p < .5 ? 2*p*p : 1 - Math.pow(-2*p + 2, 2) / 2;
      el.scrollTop = start + (end - start) * e; p < 1 ? requestAnimationFrame(step) : res(); };
    requestAnimationFrame(step);
  });
})();
"""


class Demo:
    def __init__(self, page: Page, slow: float = 1.0):
        self.page, self.slow = page, slow
        self.mouse = (W / 2, H / 2)

    async def pause(self, s: float):
        await self.page.wait_for_timeout(int(s * 1000 * self.slow))

    async def caption(self, text: str | None):
        await self.page.evaluate("t => window.__caption(t)", text)

    async def move_to(self, locator, steps: int = 28):
        box = await locator.bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        await self.page.mouse.move(x, y, steps=steps)
        self.mouse = (x, y)

    async def click(self, locator, after: float = 0.6):
        await locator.scroll_into_view_if_needed()
        await self.move_to(locator)
        await self.pause(0.35)
        await locator.click()
        await self.pause(after)

    async def scroll_to(self, locator, offset: int = 90, ms: int = 1400):
        y = await locator.evaluate(
            "(el, off) => { const s = window.__scroller(); return el.getBoundingClientRect().top - "
            "s.getBoundingClientRect().top + s.scrollTop - off; }", offset)
        await self.page.evaluate("([y, ms]) => window.__smoothScrollTo(y, ms)", [y, ms * self.slow])

    async def scroll_top(self, ms: int = 1000):
        await self.page.evaluate("ms => window.__smoothScrollTo(0, ms)", ms * self.slow)

    async def highlight(self, locator, seconds: float):
        await locator.evaluate("el => { el.dataset.prevOutline = el.style.outline; "
                               "el.style.outline = '4px solid #f59e0b'; el.style.outlineOffset = '4px'; "
                               "el.style.borderRadius = '10px'; el.style.transition = 'outline-color .3s'; }")
        await self.pause(seconds)
        await locator.evaluate("el => { el.style.outline = el.dataset.prevOutline || ''; }")


def card(page: Page, text: str):
    """Innermost Streamlit block that contains `text`."""
    return page.locator("div[data-testid='stVerticalBlock']").filter(has_text=text).last


async def open_app(page: Page, url: str):
    await page.goto(url)
    await page.get_by_role("button", name="Process all 3 sample calls").wait_for()
    await page.wait_for_timeout(1500)


async def select_sample(d: Demo, name: str):
    await d.click(d.page.locator("[data-testid='stSelectbox']").first, after=0.5)
    await d.click(d.page.get_by_role("option", name=name), after=1.0)


async def extract(d: Demo):
    await d.click(d.page.get_by_role("button", name="Extract and route"), after=0.5)
    await d.page.get_by_text("Routed tasks", exact=True).wait_for()
    await d.pause(1.0)


async def tab(d: Demo, name: str):
    await d.scroll_top(700)
    await d.click(d.page.get_by_role("tab", name=name), after=1.2)


# ------------------------------------------------------------------ full demo

async def full_demo(page: Page):
    d = Demo(page)
    await d.caption("<b>Sales Call → Task Router</b><br>AI turns a sales call into CRM updates, routed tasks and a follow-up email")
    await d.page.mouse.move(W / 2, H / 2)
    await d.pause(5)

    await d.caption("Step 1 · Process the 3 sample calls (offline mode: saved extractions, no API key)")
    await d.pause(2.5)
    await d.click(page.get_by_role("button", name="Process all 3 sample calls"), after=0.5)
    await page.get_by_text("Done: 3 calls processed").wait_for()
    await d.pause(3)

    deals = [
        ("01_finvault_discovery.txt", "Finvault Payments · fintech, India · Discovery"),
        ("02_medaxis_proposal.txt", "MedAxis Health · US hospital network · Proposal"),
        ("03_kraftwerk_negotiation.txt", "Kraftwerk Industrial · manufacturing, Germany · Negotiation"),
    ]
    for i, (sample, label) in enumerate(deals):
        if i:
            await d.caption(None)
            await d.scroll_top(900)
            await select_sample(d, sample)
        await d.caption(f"Step 2 · {label}")
        await extract(d)
        await d.caption(f"{label}<br>Deal data extracted: stage, budget, timeline, buyers, objections, risks")
        await d.scroll_to(page.get_by_text("Decision makers", exact=True), offset=260)
        await d.pause(5 if i == 0 else 3)
        await d.caption("Every action item gets an owner, a confidence score and a reason")
        await d.scroll_to(page.get_by_text("Routed tasks", exact=True), offset=40, ms=1600)
        await d.pause(6 if i == 0 else 4)
        await d.caption(f"CRM update: the fields this call filled in or changed")
        crm = page.get_by_text("CRM update", exact=True)
        await d.scroll_to(crm, offset=40, ms=1400)
        await d.pause(5 if i == 0 else 4)

    await tab(d, "Task board")
    await d.caption("Step 3 · Task board: each person's tasks, workload, confidence and the routing reason")
    await d.pause(5)
    board_end = page.get_by_text("Waiting on customer", exact=True)
    total = await board_end.evaluate(
        "el => el.getBoundingClientRect().top - window.__scroller().getBoundingClientRect().top + window.__scroller().scrollTop")
    y = 0
    while y + 300 < total - 250:
        y += 300
        await page.evaluate("([y, ms]) => window.__smoothScrollTo(y, ms)", [y, 1500])
        await d.pause(3)

    await d.caption("Step 4 · Waiting on customer: promises the customer made, tracked for follow-up")
    await d.scroll_to(board_end, offset=60, ms=1500)
    await d.highlight(page.locator("[data-testid='stDataFrame']").last, 6)

    await tab(d, "Review queue")
    await d.caption("Step 5 · Review queue: anything below 0.6 confidence waits for a human")
    await d.pause(4)
    nda = card(page, "Send the mutual NDA")
    await d.move_to(nda, steps=30)
    await d.caption("No Legal person covers APAC, so the NDA is not guessed: it goes to review")
    await d.highlight(nda, 6)
    sap = card(page, "Demo the SAP S/4HANA connector")
    await d.scroll_to(sap, offset=120)
    await d.move_to(sap, steps=30)
    await d.caption("Best-fit SE Daniel is at capacity (6/6): suggested, not auto-assigned")
    await d.highlight(sap, 6)
    case = card(page, "Explore a joint case study")
    await d.scroll_to(case, offset=200)
    await d.caption("No Marketing role on the team: a reviewer picks the owner and approves")
    await d.highlight(case, 3)
    await d.click(case.get_by_role("button", name="Approve"), after=2.5)

    await tab(d, "Process a call")
    await d.caption("Step 6 · A follow-up email to the customer, drafted from the call")
    email = page.locator("textarea").nth(1)
    await d.scroll_to(page.get_by_text("Follow-up email draft", exact=False).last, offset=40, ms=1600)
    await d.highlight(email, 4)
    await email.evaluate("el => new Promise(r => { const end = el.scrollHeight; let t0 = null;"
                         "const f = n => { t0 ??= n; const p = Math.min(1, (n - t0) / 4000); el.scrollTop = end * p;"
                         "p < 1 ? requestAnimationFrame(f) : r(); }; requestAnimationFrame(f); })")
    await d.pause(4)

    await d.scroll_top(1200)
    await d.caption("<b>LLM extracts, rules route.</b> Pydantic-validated JSON · evidence check · "
                    "human review queue<br>Best available Gemini → Groq → NVIDIA model picked automatically")
    await d.pause(6)
    await d.caption(None)
    await d.pause(1)


# ------------------------------------------------------------------ GIF: key moment

async def gif_demo(page: Page):
    d = Demo(page, slow=0.75)
    await d.caption("Process all 3 sample calls")
    await d.pause(1.2)
    await d.click(page.get_by_role("button", name="Process all 3 sample calls"), after=0.3)
    await page.get_by_text("Done: 3 calls processed").wait_for()
    await d.pause(1.2)
    await d.click(page.get_by_role("tab", name="Task board"), after=0.4)
    await d.caption("Every task routed to an owner, with confidence and a reason")
    await d.pause(2.5)
    await page.evaluate("([y, ms]) => window.__smoothScrollTo(y, ms)", [520, 1800])
    await d.pause(2.5)
    await d.scroll_top(600)
    await d.click(page.get_by_role("tab", name="Review queue"), after=0.4)
    await d.caption("Low-confidence tasks go to a human: no APAC Legal, SE at capacity")
    await d.highlight(card(page, "Send the mutual NDA"), 2.2)
    await d.highlight(card(page, "Demo the SAP S/4HANA connector"), 2.2)
    await d.pause(0.8)


# ------------------------------------------------------------------ screenshots

async def screenshots(page: Page):
    SHOTS.mkdir(parents=True, exist_ok=True)
    d = Demo(page, slow=0.3)
    await page.evaluate("document.getElementById('demo-cursor')?.remove()")

    async def shot(name):
        await page.wait_for_timeout(700)
        await page.screenshot(path=SHOTS / name)

    await page.get_by_role("button", name="Process all 3 sample calls").click()
    await page.get_by_text("Done: 3 calls processed").wait_for()
    await shot("01-sidebar-and-processing.png")

    await page.get_by_role("button", name="Extract and route").click()
    await page.get_by_text("Routed tasks", exact=True).wait_for()
    await d.scroll_to(page.get_by_text("Routed tasks", exact=True), offset=70, ms=10)
    await shot("02-routed-tasks.png")

    await select_sample(d, "02_medaxis_proposal.txt")
    await page.get_by_role("button", name="Extract and route").click()
    await page.get_by_text("MedAxis Health", exact=True).wait_for()
    await d.scroll_to(page.get_by_text("CRM update", exact=True), offset=70, ms=10)
    await page.wait_for_timeout(700)
    await card(page, "CRM update").screenshot(path=SHOTS / "03-crm-updates.png")
    await card(page, "Follow-up email draft").screenshot(path=SHOTS / "07-follow-up-email.png")

    await tab(d, "Task board")
    await shot("04-task-board.png")
    await d.scroll_to(page.get_by_text("Waiting on customer", exact=True), offset=70, ms=10)
    await shot("06-waiting-on-customer.png")

    await tab(d, "Review queue")
    await shot("05-review-queue.png")


# ------------------------------------------------------------------ runner

async def record(url: str, scenario, video_dir: Path | None):
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        kwargs = {"viewport": {"width": W, "height": H}}
        if video_dir:
            kwargs.update(record_video_dir=str(video_dir), record_video_size={"width": W, "height": H})
        else:
            kwargs["device_scale_factor"] = 1.5
        ctx = await browser.new_context(**kwargs)
        await ctx.add_init_script(OVERLAY_JS)
        page = await ctx.new_page()
        await open_app(page, url)
        await scenario(page)
        video = page.video
        await ctx.close()
        await browser.close()
        return Path(await video.path()) if video else None


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


async def main(url: str):
    DOCS.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp())

    webm = await record(url, full_demo, tmp / "full")
    # Trim the blank page-load frames at the start (~2 s).
    ffmpeg("-ss", "2", "-i", str(webm), "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(DOCS / "demo.mp4"))

    webm = await record(url, gif_demo, tmp / "gif")
    pal = tmp / "palette.png"
    vf = "fps=10,scale=960:-1:flags=lanczos"
    ffmpeg("-ss", "2", "-i", str(webm), "-vf", f"{vf},palettegen=stats_mode=diff", str(pal))
    ffmpeg("-ss", "2", "-i", str(webm), "-i", str(pal), "-lavfi",
           f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", str(DOCS / "demo.gif"))

    await record(url, screenshots, None)
    shutil.rmtree(tmp, ignore_errors=True)
    for f in [DOCS / "demo.mp4", DOCS / "demo.gif", *sorted(SHOTS.glob("*.png"))]:
        print(f"{f.relative_to(ROOT)}  {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8601")
    asyncio.run(main(ap.parse_args().url))
