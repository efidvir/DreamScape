"""Play the GPU-free demo in headless Chrome (software WebGL) and take pictures, to check
shaders and looks without a graphics card (needs Playwright; CHROME points to a browser).

usage: python dev/look.py OUT_PREFIX "line one" ["line two" ...] [--sim SECONDS] [--frames N]
       [--js CODE] [--step CODE]... [--layers blackout,whitespace,...]
Starts dev/demo.py, enters the dream, says each line, steps the dream forward and saves
OUT_PREFIX-*.png, printing console errors and shader warnings."""
import asyncio, json, os, subprocess, sys, time, urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8099


def wait_up(url, secs=60):
    t0 = time.time()
    while time.time() - t0 < secs:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


async def main():
    args = sys.argv[1:]
    out = args.pop(0)
    sim, frames, extra, layers, steps = 12.0, 3, "", [], []
    lines = []
    while args:
        a = args.pop(0)
        if a == "--sim":
            sim = float(args.pop(0))
        elif a == "--frames":
            frames = int(args.pop(0))
        elif a == "--js":
            extra = args.pop(0)
        elif a == "--layers":
            layers = args.pop(0).split(",")
        elif a == "--step":           # JS to run, then a picture (repeatable)
            steps.append(args.pop(0))
        else:
            lines.append(a)
    env = {**os.environ, "PORT": str(PORT)}
    log = open(os.path.join(REPO, "dev", "look-demo.log"), "w")
    demo = subprocess.Popen([sys.executable, "dev/demo.py"], cwd=REPO, env=env, stdout=log, stderr=log)
    try:
        if not wait_up(f"http://127.0.0.1:{PORT}/api/status"):
            print("demo did not start"); return
        from playwright.async_api import async_playwright
        async with async_playwright() as p:
            browser = await p.chromium.launch(executable_path=os.environ.get("CHROME") or None, headless=True,
                args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            page = await browser.new_page(viewport={"width": 960, "height": 600})
            msgs = []
            page.on("console", lambda m: msgs.append(f"[{m.type}] {m.text}"[:600]) if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: msgs.append(f"[pageerror] {e}"[:600]))
            await page.goto(f"http://127.0.0.1:{PORT}/")
            await page.wait_for_timeout(2500)
            await page.evaluate("""() => { const b = [...document.querySelectorAll('button')].find(x => /Enter/.test(x.textContent)); if (b) b.click(); }""")
            await page.wait_for_timeout(2500)
            await page.evaluate("""() => {
              const d = window.dreamscape.dream; d.maxDt = 1;
              d.renderer.setAnimationLoop(null);
              window.__sim = (secs) => { const w = window.dreamscape.world, dt = 1 / 15;
                for (let i = 0; i < secs * 15; i++) { d.elapsed += dt; d.step(d.elapsed, dt); w.update(d.elapsed, dt); }
                d.composer.render(dt); };
              window.__scenes = 0; window.dreamscape.net.on('scene', () => window.__scenes++);
            }""")
            for line in lines:
                n0 = await page.evaluate("window.__scenes")
                await page.evaluate("(t) => window.dreamscape.say(t)", line)
                for _ in range(60):
                    await page.wait_for_timeout(500)
                    if await page.evaluate("window.__scenes") > n0:
                        break
                await page.evaluate("() => window.__sim(3)")
                await page.wait_for_timeout(1500)        # paintings arrive
            if extra:
                print("js:", await page.evaluate(extra))
            for i, code in enumerate(steps):
                print(f"step {i}:", await page.evaluate(code))
                await page.wait_for_timeout(2200)
                await page.screenshot(path=f"{out}-step{i}.png")
            for layer in layers:
                await page.evaluate("(l) => { window.dreamscape.world.setArc(l); window.__sim(9); }", layer)
                await page.screenshot(path=f"{out}-{layer}.png")
            for k in range(frames):
                await page.evaluate(f"() => window.__sim({sim / max(1, frames)})")
                await page.screenshot(path=f"{out}-{k}.png")
            info = await page.evaluate("""() => { const w = window.dreamscape.world;
              return { setting: w.settingKind, things: [...w.entities.keys()], haze: window.dreamscape.dream.haze.toFixed(2),
                       painted: w.paintK.toFixed(2) }; }""")
            print(json.dumps(info))
            await browser.close()
        seen = set()
        for m in msgs:
            if m not in seen:
                seen.add(m); print(m)
    finally:
        demo.terminate()
        try:
            demo.wait(5)
        except Exception:
            demo.kill()


asyncio.run(main())
