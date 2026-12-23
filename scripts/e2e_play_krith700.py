"""MANUAL browser test: real games through the React UI against a live backend (4 scenarios).
Not collected by pytest. Needs: vite on :5173, playwright, python-chess, stand-in models (see docs/imitation.md).
Env: E2E_DIR (folder with live/*.joblib), UVICORN (path to uvicorn), CHROME (optional browser path).
Uses SYNTHETIC models: it checks the app plumbing, not imitation quality."""
import json, os, subprocess, sys, time, random
import chess
from playwright.sync_api import sync_playwright

S = os.environ["E2E_DIR"]  # folder holding live/classifier.joblib, live/ranker/model.joblib, live/fallback.joblib, plus venv/bin/uvicorn
BACKEND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend")
FRONT = "http://localhost:5173"
results = []

def check(name, cond, extra=""):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""))

def start_backend(env_extra):
    env = dict(os.environ, PYTHONPATH=BACKEND, **env_extra)
    for k in ("KRITH_700_MODEL_FILE", "KRITH_700_ENGINE", "KRITH_700_RANKER_FILE"):
        if k not in env_extra: env.pop(k, None)
    p = subprocess.Popen([os.environ.get("UVICORN", "uvicorn"), "app.main:app", "--port", "8000"], cwd=BACKEND, env=env,
                         stdout=open(f"{S}/live_uv.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(40):
        try:
            import urllib.request; urllib.request.urlopen("http://localhost:8000/api/health", timeout=1); break
        except Exception: time.sleep(0.3)
    return p

def drag(page, a, b):
    page.locator(f"[data-square='{a}']").drag_to(page.locator(f"[data-square='{b}']"))

def play_vs_krith(page, user_white, max_moves, rng, begin=None):
    """Real browser game. Listeners are attached BEFORE any action so no reply is missed."""
    requests_seen, responses = [], []
    h1 = lambda r: requests_seen.append(json.loads(r.post_data)) if "/api/moves/predict" in r.url and r.post_data else None
    h2 = lambda r: responses.append(r.json()) if "/api/moves/predict" in r.url and r.ok else None
    page.on("request", h1); page.on("response", h2)
    board = chess.Board(); st = {"bot": 0, "legal": True}
    def absorb(expected):
        deadline = time.time() + 8
        while len(responses) < expected and time.time() < deadline: page.wait_for_timeout(100)
        if len(responses) < expected:
            print("  no bot response; fen", board.fen()); return False
        uci = responses[expected - 1]["predictions"][0]["uci"]; mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            print("  ILLEGAL bot move", uci, board.fen()); st["legal"] = False; return False
        board.push(mv); st["bot"] += 1; page.wait_for_timeout(400); return True
    if begin: begin()
    ok = True
    if not user_white: ok = absorb(1)
    n = 0
    while ok and n < max_moves and not board.is_game_over():
        mv = rng.choice(list(board.legal_moves))
        if mv.promotion and mv.promotion != chess.QUEEN: mv = chess.Move(mv.from_square, mv.to_square, chess.QUEEN)
        drag(page, chess.square_name(mv.from_square), chess.square_name(mv.to_square)); page.wait_for_timeout(200)
        board.push(mv); n += 1
        if board.is_game_over(): break
        ok = absorb(st["bot"] + 1)
    page.remove_listener("request", h1); page.remove_listener("response", h2)
    return st["bot"], st["legal"], requests_seen, board

def open_play(page):
    page.goto(FRONT + "/play"); page.wait_for_selector("[data-square='e2']")
    page.locator("input[value=krith_700]").check(force=True)
    page.wait_for_timeout(200)

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None, args=["--no-sandbox"])

    # ---------- Scenario 1: original classifier, personal model only ----------
    srv = start_backend({"KRITH_700_MODEL_FILE": f"{S}/live/classifier.joblib"})
    pg = b.new_page(viewport={"width": 1366, "height": 900}); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    open_play(pg)
    check("Krith 700 opponent is selectable", pg.locator("input[value=krith_700]").is_enabled())
    n, legal, reqs, board = play_vs_krith(pg, True, 25, random.Random(1))
    check("S1 White: Krith 700 answered every move with a legal move", n >= 10 and legal, f"{n} bot moves")
    check("S1 every request asked for the personalised model only (use_tactics=false)", reqs and all(r.get("use_tactics") is False for r in reqs), f"{len(reqs)} requests")
    hist = pg.inner_text("body")
    check("S1 move history shows the game", "1." in hist and "No moves yet" not in hist)
    pg.screenshot(path=f"{S}/live_s1.png")
    pg.get_by_role("button", name="Undo").click(); pg.wait_for_timeout(300)
    pg.get_by_role("button", name="Flip board").click(); pg.wait_for_timeout(200)
    pg.get_by_role("button", name="New Game").click(); pg.wait_for_timeout(300)
    check("S1 Undo / Flip / New Game still work", "No moves yet" in pg.inner_text("body"))
    # as Black: bot (White) must move first
    def go_black():
        pg.get_by_role("button", name="black", exact=True).click(); pg.wait_for_timeout(200)
        pg.locator("input[value=krith_700]").check(force=True)
    n, legal, reqs, board = play_vs_krith(pg, False, 12, random.Random(2), begin=go_black)
    check("S1 Black: Krith 700 (White) moved first and kept answering legally", n >= 6 and legal, f"{n} bot moves")
    check("S1 no JavaScript errors", not errs, "; ".join(errs[:2]))
    pg.close(); srv.terminate(); srv.wait()

    # ---------- Scenario 2: ranker engine ----------
    srv = start_backend({"KRITH_700_MODEL_FILE": f"{S}/live/classifier.joblib", "KRITH_700_ENGINE": "ranker",
                         "KRITH_700_RANKER_FILE": f"{S}/live/ranker/model.joblib"})
    pg = b.new_page(viewport={"width": 1366, "height": 900}); open_play(pg)
    srcs = []
    pg.on("response", lambda r: srcs.append(r.json()["predictions"][0]["source"]) if "/api/moves/predict" in r.url and r.ok else None)
    n, legal, reqs, board = play_vs_krith(pg, True, 20, random.Random(3))
    check("S2 ranker engine: legal replies through the browser", n >= 10 and legal, f"{n} bot moves")
    check("S2 replies come from the ranker, never a fallback", srcs and set(srcs) == {"ranker"}, str(set(srcs)))
    pg.close(); srv.terminate(); srv.wait()

    # ---------- Scenario 3: model file missing -> clear error ----------
    srv = start_backend({"KRITH_700_MODEL_FILE": f"{S}/live/does_not_exist.joblib"})
    pg = b.new_page(viewport={"width": 1366, "height": 900}); open_play(pg)
    drag(pg, "e2", "e4"); pg.wait_for_selector("[role=alert]", timeout=8000)
    msg = pg.locator("[role=alert]").first.inner_text()
    check("S3 missing model: an error is displayed, not a silent freeze", "failed" in msg.lower() or "status" in msg.lower(), msg)
    pg.get_by_role("button", name="New Game").click(); pg.wait_for_timeout(300)
    check("S3 UI recovers with New Game", pg.locator("[role=alert]").count() == 0)
    pg.close(); srv.terminate(); srv.wait()

    # ---------- Scenario 4: model has no learned legal move -> explicit notice ----------
    srv = start_backend({"KRITH_700_MODEL_FILE": f"{S}/live/fallback.joblib"})
    pg = b.new_page(viewport={"width": 1366, "height": 900}); open_play(pg)
    reqs = []; pg.on("response", lambda r: reqs.append(r.json()) if "/api/moves/predict" in r.url and r.ok else None)
    drag(pg, "e2", "e4"); pg.wait_for_selector("text=no learned move", timeout=8000)
    check("S4 fallback notice shown to the user", True)
    check("S4 backend flagged it and the game did not freeze",
          reqs and reqs[0]["fallback_used"] and "no_learned_legal_move" in reqs[0]["flags"]
          and "White to move" in pg.inner_text("[role=status]"), reqs[0]["flags"] if reqs else "")
    pg.screenshot(path=f"{S}/live_s4.png")
    pg.close(); srv.terminate(); srv.wait()
    b.close()

failed = [n for n, ok in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} browser checks passed", "" if not failed else f"FAILED: {failed}")
