"""Pickswise predictions for today's games, matched to the games on the page.

Reads https://www.pickswise.com/nba/picks/ (plain server-rendered page: each pick card has the game link, the pick,
and a 3-4 line summary), matches every card to a game in data/schedule.csv (same two teams; Pickswise dates its games in US Eastern, the schedule keeps that date too),
and writes data/pickswise_latest.json for index.html.

A game can have several picks (spread, money line, total, player props): all of them are kept.
If the page cannot be read or nothing can be parsed, the old file is left alone and the script says why.

Run:  python scripts/pickswise.py            (fetch the live page)
      python scripts/pickswise.py --file page.html   (parse a saved copy, for testing)
"""
import csv
import json
import re
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lines import TEAM_CODES  # noqa: E402

DATA = Path("data")
OUT = DATA / "pickswise_latest.json"
URL = "https://www.pickswise.com/nba/picks/"
GMT8 = timezone(timedelta(hours=8))
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
BOOKS = ["EDGE Boost", "BetMGM", "Fanatics", "Bet365", "DraftKings", "FanDuel", "Caesars", "ESPN BET", "BetRivers", "Novig", "ProphetX", "Betr", "Dabble", "Sleeper", "ParlayPlay", "Polymarket", "Onyx Odds", "FanDuel Predicts"]
GAME_RE = re.compile(r"/nba/games/([a-z0-9\-]+?)-nba-(\d{4}-\d{2}-\d{2})-(\d{4})/?$")


class Anchors(HTMLParser):
    """Collects every link as (href, text), in page order."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.items, self._href, self._buf, self._depth = [], None, [], 0

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href = dict(attrs).get("href", "")
            self._buf, self._depth = [], 1
        elif self._href is not None and tag in ("br", "p", "div", "span"):
            self._buf.append(" ")

    def handle_endtag(self, tag):
        if tag == "a" and self._href is not None:
            self.items.append((self._href, re.sub(r"\s+", " ", "".join(self._buf)).strip()))
            self._href = None

    def handle_data(self, data):
        if self._href is not None:
            self._buf.append(data)


def slug_teams(slug):
    """'cleveland-cavaliers-san-antonio-spurs' -> ['CLE', 'SA'] in the order they appear (home first on Pickswise)."""
    found = []
    for name, code in TEAM_CODES.items():
        s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        i = slug.find(s)
        if i >= 0 and not any(c == code for _, c in found):
            found.append((i, code))
    return [c for _, c in sorted(found)]


def is_pick_text(t):
    """The pick link reads like 'Spread - Phoenix Suns +4.5 EDGE Boost', 'Over 225.5 EDGE Boost' or
    'Nikola Jokic Over 25.5 Points DraftKings'; the other offer links are just 'BetMGM +180', 'Bet Now' or 'EDGE Boost'."""
    t = t.strip()
    if len(t) < 6 or re.fullmatch(r"(bet now|claim.*|edge boost|read more)", t, re.I):
        return False
    return not re.match(r"^(%s) [+-]?\d+$" % "|".join(re.escape(b) for b in BOOKS), t)


def clean_pick(text):
    """The page's pick link is the pick plus the best price and the book, e.g. 'Under 236.5 +100 Novig' or
    'Over 233.5 o233.5 -105 DraftKings' (a totals price is written 'o233.5 -105', which repeated the line).
    Keep only the pick itself: 'Under 236.5', 'Over 233.5', 'Spread - Phoenix Suns +4.5', 'Moneyline - Denver Nuggets'."""
    t = re.sub(r"\s+", " ", text).strip()
    book_re = re.compile(r"\s*(?:%s)$" % "|".join(re.escape(b) for b in sorted(BOOKS, key=len, reverse=True)), re.I)
    odds_re = re.compile(r"\s+(?:[ou]\d+(?:\.\d+)?|[+-]\d{3,4}|even|ev)$", re.I)   # 'o233.5', 'u233.5', '-105', '+100'
    dup_re = re.compile(r"(\s[+-]?\d+(?:\.\d+)?)\1$")   # 'Phoenix Suns -6.5 -6.5' -> the spread written twice
    while True:
        n = dup_re.sub(r"\1", odds_re.sub("", book_re.sub("", t))).strip()
        if n == t or not n:
            return t
        t = n


def parse(html):
    """Returns a list of cards: {teams, date, pick, blurb, url, pick_id}. One card per pick."""
    p = Anchors()
    p.feed(html)
    cards, cur = [], None
    for href, text in p.items:
        m = GAME_RE.search(href.split("?")[0])
        if m and not href.rstrip("/").endswith("/picks"):
            cur = {"teams": slug_teams(m.group(1)), "date": m.group(2), "pick": "", "blurb": "", "pick_id": "", "url": "https://www.pickswise.com" + m.group(0) if href.startswith("/") else href}
            cards.append(cur)
            continue
        if cur is None:
            continue
        if "offer-redirect" in href and "pick_id=" in href and not cur["pick"] and is_pick_text(text):
            cur["pick"] = clean_pick(text)
            cur["pick_id"] = re.search(r"pick_id=(\d+)", href).group(1)
        elif "/picks" in href and "/nba/games/" in href and len(text) > 60 and not cur["blurb"]:
            cur["blurb"] = text
    return [c for c in cards if len(c["teams"]) == 2 and (c["pick"] or c["blurb"])]


def load_schedule():
    rows = list(csv.DictReader(open(DATA / "schedule.csv", newline="", encoding="utf-8")))
    return [r for r in rows if r["state"] == "pre"]


def match(cards, sched):
    games, unmatched, seen = {}, [], set()
    for c in cards:
        pair = set(c["teams"])
        hit = [r for r in sched if {r["home"], r["away"]} == pair and r["game_date_et"] == c["date"]] or \
              [r for r in sched if {r["home"], r["away"]} == pair and abs((datetime.fromisoformat(r["game_date_et"]) - datetime.fromisoformat(c["date"])).days) <= 1]
        if len(hit) != 1:
            unmatched.append(f"{'/'.join(c['teams'])} {c['date']}")
            continue
        key = (hit[0]["event_id"], c["pick_id"] or c["pick"])
        if key in seen:
            continue
        seen.add(key)
        g = games.setdefault(hit[0]["event_id"], {"home": hit[0]["home"], "away": hit[0]["away"], "picks": []})
        g["picks"].append({"pick": c["pick"], "blurb": c["blurb"], "url": c["url"]})
    return games, unmatched


def run(argv):
    if "--file" in argv:
        html = Path(argv[argv.index("--file") + 1]).read_text(encoding="utf-8")
    else:
        req = urllib.request.Request(URL, headers={"User-Agent": UA, "Accept": "text/html", "Accept-Language": "en-US,en;q=0.9"})
        html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
    cards = parse(html)
    if not cards:
        print(f"WARNING: no pick cards found on the Pickswise page ({len(html)} characters downloaded, {html.count(chr(60)+'a ')} links; the layout may have changed, the site may have blocked the request, or there are no picks yet). Old file kept.")
        return 0
    games, unmatched = match(cards, load_schedule())
    now = datetime.now(timezone.utc)
    out = {"generated": now.astimezone(GMT8).strftime("%d/%m/%Y %H:%M") + " GMT+8", "epoch": int(now.timestamp()),
           "source": URL, "cards_found": len(cards), "unmatched": unmatched, "games": games}
    DATA.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Pickswise: {len(cards)} pick cards, {len(games)} games matched, {len(unmatched)} unmatched {unmatched}. Wrote {OUT}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run(sys.argv[1:]))
    except Exception as e:  # never break the daily run over this
        print(f"WARNING: Pickswise step failed: {e}. Old file kept.")
        sys.exit(0)
