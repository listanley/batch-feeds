#!/usr/bin/env python3
"""The Batch tag-feed bridge.

deeplearning.ai sits behind a Cloudflare challenge that blocks plain server
fetches (the rss-reader Zo app gets HTTP 403). Hermes' web_extract fetcher
passes the challenge, so this script:

  1. reads the three tag pages (letters / data-points / research),
  2. fetches full text + publication date for NEW articles only (state.json),
  3. builds RSS 2.0 with <content:encoded> full HTML (reader renders it and
     can AI-summarize/translate without fetching the blocked article page),
  4. pushes to github.com/listanley/batch-feeds (public) -> raw URLs are
     subscribed in the rss-reader app.

Run inside execute_code (needs hermes_tools.web_extract):
    import sys; sys.path.insert(0, '/root/projects/batch-feeds')
    import update; update.main()

Stdlib only. Never pushes an empty feed: on fetch failure the previous XML
is kept and the error is reported.
"""
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path
from xml.sax.saxutils import escape

from hermes_tools import web_extract

ROOT = Path(__file__).resolve().parent
TAGS = {
    "letters": ("Letters — Andrew Ng", "https://www.deeplearning.ai/the-batch/tag/letters"),
    "data-points": ("Data Points", "https://www.deeplearning.ai/the-batch/tag/data-points"),
    "research": ("Machine Learning Research", "https://www.deeplearning.ai/the-batch/tag/research"),
}
MAX_ITEMS = 20
ARTICLE_LINK_RE = re.compile(r"\((https://www\.deeplearning\.ai/the-batch/(?!tag/)[^)\s]+)\)")
IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)[^)]*\)")


def log(msg):
    print(f"[batch-feeds] {msg}", flush=True)


def fetch(urls):
    """web_extract in batches of 5; return {url: content} for successes.

    Paced + one retry round: the keyless extract backend rate-limits bursts.
    """
    out, failed = {}, []
    for i in range(0, len(urls), 5):
        batch = urls[i:i + 5]
        res = web_extract(batch, char_limit=30000)
        for r in res.get("results", []):
            if r.get("content") and not r.get("error"):
                out[r["url"]] = r["content"]
            else:
                failed.append(r.get("url"))
                log(f"FETCH FAIL {r.get('url')}: {str(r.get('error'))[:120]}")
        if i + 5 < len(urls):
            time.sleep(2)
    if failed:
        time.sleep(8)
        log(f"retrying {len(failed)} failed URLs")
        for i in range(0, len(failed), 5):
            res = web_extract(failed[i:i + 5], char_limit=30000)
            for r in res.get("results", []):
                if r.get("content") and not r.get("error"):
                    out[r["url"]] = r["content"]
            if i + 5 < len(failed):
                time.sleep(2)
    return out


def parse_tag_page(md):
    """Parse items from the tag page markdown.

    The extractor emits three layouts (varies between calls):
      A: ### [title](link) \\n excerpt
      B: ### title \\n excerpt \\n [title](link)![next image]...
      C: nav chrome + ## title \\n excerpt \\n Month D, YYYY · N min read \\n [](link)
    Images use the article title as alt text (A/B); C carries dates inline.
    """
    images = {alt.strip(): url for alt, url in IMG_RE.findall(md)}
    items, seen = [], set()
    chunks = re.split(r"^#{2,3}\s+", md, flags=re.M)[1:]
    for chunk in chunks:
        lines = chunk.split("\n")
        head = lines[0].strip()
        m = re.match(r"\[([^\]]+)\]", head)
        title = (m.group(1) if m else head).strip()
        lm = ARTICLE_LINK_RE.search(chunk)
        if not lm or not title:
            continue
        link = lm.group(1)
        if link in seen:
            continue
        seen.add(link)
        excerpt, date = "", None
        for ln in lines[1:]:
            s = ln.strip()
            if not s or s[0] in "![#":
                continue
            dm = re.match(r"^([A-Za-z]{3,9})\.?\s+(\d{1,2}),\s+(\d{4})", s)
            if dm:
                mon = MONTHS.get(dm.group(1).lower())
                if mon:
                    date = f"{dm.group(3)}-{mon:02d}-{int(dm.group(2)):02d}"
                continue
            if not excerpt:
                excerpt = s
        items.append({
            "title": title,
            "link": link,
            "excerpt": excerpt,
            "image": images.get(title, ""),
            "date": date,
        })
    return items


MONTHS = {m.lower(): i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"])}
MONTHS.update({m[:3].lower(): v for m, v in list(MONTHS.items()) if len(m) > 3})


def parse_article(md):
    """Return (iso_date or None, body_markdown).

    Extractor variants: 'Published: YYYY-MM-DD' metadata header, inline
    'Published Dec 04, 2026', or 'Published\\n[Nov 27, 2026](url)' with the
    date on the next line / inside a link. Nav-chrome/challenge pages have
    none of these and fail the prose gate below.
    """
    if not md:
        return None, ""
    date = None
    cut = 0
    m = re.search(r"Published:\s*(\d{4}-\d{2}-\d{2})", md[:600])
    if m:
        date = m.group(1)
        cut = m.end()
    m2 = re.search(
        r"Published:?\s*\[?\s*([A-Za-z]{3,9})\.?\s+(\d{1,2}),?\s+(\d{4})",
        md[:1200])
    if m2:
        mon = MONTHS.get(m2.group(1).lower())
        if mon:
            date = date or f"{m2.group(3)}-{mon:02d}-{int(m2.group(2)):02d}"
            cut = max(cut, m2.end())
    body = md[cut:].strip()
    body = re.sub(r"^\]\([^)]*\)\s*", "", body)  # leftover link tail
    body = re.sub(r"^(#[^\n]*\n+)+", "", body)
    body = re.sub(r"\n*©\s*\d{4}\s*DeepLearning\.AI\s*$", "", body)
    # prose gate: nav/challenge pages are link lists, articles are prose
    prose = re.sub(r"!?\[[^\]]*\]\([^)]*\)", "", body)
    prose = re.sub(r"[#*>\-|`]", "", prose)
    if len(prose.strip()) < 600:
        return date, ""
    return date, body.strip()


def image_date(url):
    """Fallback date from image filenames, e.g. Data-Points-2026.12.07.webp."""
    m = re.search(r"(20\d{2})[.\-/](\d{1,2})[.\-/](\d{1,2})", url or "")
    if m:
        y, mo, d = map(int, m.groups())
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y}-{mo:02d}-{d:02d}"
    return None


def md_to_html(md):
    """Minimal markdown -> HTML (paragraphs, headings, lists, emphasis, links, images)."""
    def inline(s):
        s = escape(s)
        s = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)[^)]*\)", r'<img src="\2" alt="\1">', s)
        s = re.sub(r"\[([^\]]+)\]\(([^)\s]+)[^)]*\)", r'<a href="\2">\1</a>', s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", s)
        return s

    html, para, in_list = [], [], False
    for ln in md.split("\n"):
        s = ln.strip()
        if not s:
            if para:
                html.append("<p>" + inline(" ".join(para)) + "</p>")
                para = []
            if in_list:
                html.append("</ul>")
                in_list = False
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            if para:
                html.append("<p>" + inline(" ".join(para)) + "</p>")
                para = []
            if in_list:
                html.append("</ul>")
                in_list = False
            lvl = min(len(m.group(1)) + 2, 6)
            html.append(f"<h{lvl}>" + inline(m.group(2)) + f"</h{lvl}>")
            continue
        m = re.match(r"^[-*•]\s+(.*)$", s)
        if m:
            if para:
                html.append("<p>" + inline(" ".join(para)) + "</p>")
                para = []
            if not in_list:
                html.append("<ul>")
                in_list = True
            html.append("<li>" + inline(m.group(1)) + "</li>")
            continue
        if in_list:
            html.append("</ul>")
            in_list = False
        para.append(s)
    if para:
        html.append("<p>" + inline(" ".join(para)) + "</p>")
    if in_list:
        html.append("</ul>")
    return "\n".join(html)


def rfc822(iso):
    if not iso:
        return None
    try:
        dt = datetime.strptime(iso, "%Y-%m-%d").replace(hour=12, tzinfo=timezone.utc)
        return format_datetime(dt)
    except ValueError:
        return None


def build_rss(tag, label, items):
    now = format_datetime(datetime.now(timezone.utc))
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/" xmlns:media="http://search.yahoo.com/mrss/">',
        "<channel>",
        f"<title>The Batch — {escape(label)}</title>",
        f"<link>{TAGS[tag][1]}</link>",
        f"<description>DeepLearning.AI The Batch, {escape(label)} section. Bridge feed generated by Hermes (deeplearning.ai blocks direct server fetches).</description>",
        f"<lastBuildDate>{now}</lastBuildDate>",
    ]
    for it in items:
        parts.append("<item>")
        parts.append(f"<title>{escape(it['title'])}</title>")
        parts.append(f"<link>{escape(it['link'])}</link>")
        parts.append(f"<guid isPermaLink=\"true\">{escape(it['link'])}</guid>")
        pd = rfc822(it.get("date"))
        if pd:
            parts.append(f"<pubDate>{pd}</pubDate>")
        parts.append(f"<description>{escape(it.get('excerpt') or it['title'])}</description>")
        body_html = it.get("body_html") or ""
        if body_html:
            parts.append("<content:encoded><![CDATA[" + body_html.replace("]]>", "]]&gt;") + "]]></content:encoded>")
        if it.get("image"):
            parts.append(f'<media:content url="{escape(it["image"], {chr(34): "&quot;"})}" medium="image"/>')
        parts.append("</item>")
    parts.append("</channel></rss>")
    return "\n".join(parts)


def git(*args):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def main():
    state_path = ROOT / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    pages = fetch([u for _, u in TAGS.values()])
    if len(pages) < len(TAGS):
        missing = [t for t, (_, u) in TAGS.items() if u not in pages]
        log(f"WARNING: tag pages missing: {missing} — keeping their previous XML")

    # collect new article URLs across tags
    parsed, new_urls = {}, []
    for tag, (_, url) in TAGS.items():
        if url not in pages:
            continue
        items = parse_tag_page(pages[url])
        if not items:
            log(f"WARNING: 0 items parsed for {tag} — keeping previous XML")
            continue
        parsed[tag] = items
        known = state.get(tag, {})
        for it in items:
            prev = known.get(it["link"]) or {}
            if not prev.get("body_html"):
                new_urls.append(it["link"])
    new_urls = list(dict.fromkeys(new_urls))
    log(f"new articles to fetch: {len(new_urls)}")
    articles = fetch(new_urls) if new_urls else {}

    # Cache-buster round: the extractor cache keeps serving dateless
    # variants for some URLs; a query suffix forces a fresh render.
    bust = []
    for tag, items in parsed.items():
        known = state.get(tag, {})
        for it in items[:MAX_ITEMS]:
            prev = known.get(it["link"]) or {}
            art = articles.get(it["link"])
            adate, body = parse_article(art) if art else (None, "")
            have_date = adate or it.get("date") or prev.get("date") or image_date(it.get("image") or prev.get("image"))
            have_body = bool(body or prev.get("body_html"))
            if not (have_date and have_body):
                bust.append(it["link"])
    bust = list(dict.fromkeys(bust))
    if bust:
        log(f"cache-buster retry: {len(bust)}")
        fresh = fetch([u + "?hb=2" for u in bust])
        for u in bust:
            c = fresh.get(u + "?hb=2")
            if c:
                d2, b2 = parse_article(c)
                if d2 and b2:
                    articles[u] = c

    changed = False
    for tag, items in parsed.items():
        known = state.get(tag, {})
        merged, in_parse = [], set()
        for it in items[:MAX_ITEMS]:
            link = it["link"]
            in_parse.add(link)
            prev = known.get(link) or {}
            art = articles.get(link)
            adate, body = parse_article(art) if art else (None, "")
            date = adate or it.get("date") or prev.get("date") or image_date(it.get("image") or prev.get("image")) or image_date(art)
            body_html = md_to_html(body) if body else prev.get("body_html", "")
            m_it = {**it, "date": date, "body_html": body_html}
            if body_html:
                known[link] = m_it
                if date:
                    changed = True
                else:
                    log(f"body but no date for {link} — will retry next run")
            else:
                log(f"incomplete fetch for {link} — will retry next run")
            merged.append(m_it)
        # a partial page extraction must never shrink the feed: keep older
        # cached items (with body) that this parse didn't surface
        for link, prev in known.items():
            if len(merged) >= MAX_ITEMS:
                break
            if link not in in_parse and prev.get("title"):
                merged.append(prev)
        if len(items) < len(known):
            log(f"{tag}: partial page ({len(items)} parsed vs {len(known)} cached) — merged")
        state[tag] = dict(list(known.items())[:60])
        xml = build_rss(tag, TAGS[tag][0], merged)
        out = ROOT / f"{tag}.xml"
        if not out.exists() or out.read_text() != xml:
            out.write_text(xml)
            changed = True
        log(f"{tag}: {len(merged)} items, dated {sum(1 for i in merged if i.get('date'))}")

    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=1))
    if changed:
        git("add", "-A")
        status = git("status", "--porcelain")
        if status:
            git("commit", "-m", f"feed update {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
            git("push", "origin", "main")
            log("pushed to GitHub")
        else:
            log("no effective change")
    else:
        log("no change — nothing pushed")
    return {"changed": changed, "tags": {t: len(state.get(t, {})) for t in TAGS}}


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    print(main())
