"""
Scheduled LinkedIn poster (runs in GitHub Actions, no Streamlit needed).

Reads schedule.csv. For the first row that is due and has no status, it
  1. uses the row's topic (or invents one from NICHE if the topic is blank),
  2. writes the post with Groq,
  3. publishes it to LinkedIn,
  4. writes the result back to schedule.csv.

Environment variables
  GROQ_API_KEY          required
  LINKEDIN_ACCESS_TOKEN required (member token, ~60 days)
  GROQ_MODEL            optional (default openai/gpt-oss-120b)
  LINKEDIN_API_VERSION  optional (default 202609; newer ones are tried on 426)
  TIMEZONE              default Asia/Karachi
  NICHE                 used to invent topics when a row has none
  PERSONA               who you are (shapes the voice; no invented experiences)
  REAL_EXPERIENCES      optional TRUE facts the AI may mention (projects, skills, years)
  IMAGE_MODE            card (default) | photo | none
  IMAGE_LAYOUT          auto (default) | flow | compare | list
  AUTHOR_NAME           name shown in the image footer
  ACCENT_COLOR          hex colour for the card, e.g. #FFB703
  PEXELS_API_KEY        only for IMAGE_MODE=photo (free at pexels.com/api)
  LANGUAGE, HASHTAGS, VISIBILITY, DRY_RUN=1 (generate only; saves preview.png)
"""

import csv
import os
import re
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import requests
from groq import Groq, NotFoundError

import visuals

SCHEDULE_FILE = "schedule.csv"
FIELDS = ["datetime", "topic", "tone", "audience", "status", "post_url"]
MAX_POST_CHARS = 3000
MAX_LATE_HOURS = 48  # rows older than this are marked "missed", not posted

TZ = ZoneInfo(os.getenv("TIMEZONE", "Asia/Karachi"))
NICHE = os.getenv("NICHE", "software development and AI")
LANGUAGE = os.getenv("LANGUAGE", "English")
PERSONA = os.getenv(
    "PERSONA",
    "A software developer who shares practical, honest insights about software development and AI.")
REAL_EXPERIENCES = os.getenv("REAL_EXPERIENCES", "").strip()
HASHTAGS = int(os.getenv("HASHTAGS", "3"))
VISIBILITY = os.getenv("VISIBILITY", "PUBLIC")
DRY_RUN = os.getenv("DRY_RUN") == "1"
IMAGE_MODE = os.getenv("IMAGE_MODE", "card").strip().lower()
AUTHOR_NAME = os.getenv("AUTHOR_NAME", "")
ACCENT_COLOR = os.getenv("ACCENT_COLOR", "#FFB703")
PEXELS_API_KEY = os.getenv("PEXELS_API_KEY", "")
IMAGE_LAYOUT = os.getenv("IMAGE_LAYOUT", "auto").strip().lower()

FALLBACK_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
]

SYSTEM_PROMPT = """You are an expert LinkedIn ghostwriter. Write ONE ready-to-publish post.

Structure:
1. Hook: a first line under 12 words that earns the "see more" click.
2. Body: 1-2 line paragraphs separated by blank lines. One clear point, supported by a specific example or 3-5 concise points.
3. Takeaway: one sentence summarizing the lesson.
4. Closing: a specific question or call to action that invites comments.

Rules:
- Plain text only. No markdown, no **bold**, no # headings. Use "•" or "-" for lists.
- Be specific and concrete. Never invent statistics, quotes, clients, or personal facts.
- AUTHENTICITY: do NOT claim first-person experiences, projects, jobs, employers, results, or numbers ("I built...", "I stopped...", "my team saw...") unless they appear under REAL EXPERIENCES. Write from general knowledge and observation instead, using "you", "teams", "developers", or "a common pattern is...". First-person OPINIONS are fine ("I think", "in my view").
- If the topic is worded as a personal story ("what I learned", "I stopped"), reframe it into a general insight without claiming the experience.
- Avoid clichés: "I'm thrilled to announce", "in today's fast-paced world", "game-changer", "unlock", "delve", "leverage".
- Sound like a person talking to a colleague: simple words, varied sentence length, no hype.
- Output ONLY the post text. No preface, no explanation, no surrounding quotes."""


# ---------------------------------------------------------------- Groq ----
def chat(client: Groq, messages: list, max_tokens: int = 4000) -> str:
    models = []
    for m in [os.getenv("GROQ_MODEL")] + FALLBACK_MODELS:
        if m and m not in models:
            models.append(m)
    last = None
    for model in models:
        try:
            kwargs = {}
            if model.startswith("openai/gpt-oss"):
                kwargs["extra_body"] = {"reasoning_effort": "low"}
            out = client.chat.completions.create(
                model=model, messages=messages, temperature=0.8,
                max_tokens=max_tokens, **kwargs)
            text = (out.choices[0].message.content or "").strip()
            if text:
                return text
            last = RuntimeError(f"{model} returned an empty reply")
        except NotFoundError as e:
            last = e
    raise RuntimeError(f"No working Groq model. Last error: {last}")


def make_topic(client: Groq, recent: list) -> str:
    avoid = "\n".join(f"- {t}" for t in recent[-15:]) or "- (none yet)"
    prompt = (
        f"Suggest ONE specific, fresh LinkedIn post topic for a professional in: {NICHE}.\n"
        f"It must be a concrete angle (a framework, common mistake, how-to, or opinion), not a broad subject.\n"
        "Word it so it does NOT depend on personal experience (avoid 'what I learned' or 'my first...').\n"
        f"Do not repeat or closely resemble these recent topics:\n{avoid}\n"
        "Output only the topic as one line, no quotes."
    )
    topic = chat(client, [{"role": "user", "content": prompt}], 1500)
    return topic.splitlines()[0].strip().strip('"')


def make_post(client: Groq, topic: str, tone: str, audience: str) -> str:
    prompt = (
        f"Author persona: {PERSONA}\n"
        f"REAL EXPERIENCES (the only personal facts you may mention): "
        f"{REAL_EXPERIENCES or 'none - do not claim any personal experience'}\n"
        f"Topic: {topic}\n"
        f"Tone: {tone or 'Professional'}\n"
        f"Target audience: {audience or 'General professional audience'}\n"
        f"Language: {LANGUAGE}\n"
        f"Target length: about 900 characters (hard max {MAX_POST_CHARS}).\n"
        f"Hashtags: add exactly {HASHTAGS} relevant hashtags at the end.\n"
        "Emojis: use a few, sparingly.\n"
        "Call to action: end with a short question that invites comments."
    )
    text = chat(client, [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt}])
    text = text.strip().strip('"').strip()
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"(?m)^#{1,6}\s+", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text[:MAX_POST_CHARS]


# ------------------------------------------------------------ LinkedIn ----
class TokenExpired(Exception):
    pass


def escape_commentary(text: str) -> str:
    reserved = r"\|{}@[]()<>*_~"  # '#' left alone so hashtags work
    return "".join("\\" + c if c in reserved else c for c in text)


def recent_versions(n: int = 8) -> list:
    now = datetime.now()
    y, m, out = now.year, now.month, []
    for _ in range(n):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        out.append(f"{y}{m:02d}")
    return out


def member_urn(token: str) -> str:
    r = requests.get("https://api.linkedin.com/v2/userinfo",
                     headers={"Authorization": f"Bearer {token}"}, timeout=30)
    if r.status_code == 401:
        raise TokenExpired("LinkedIn token expired. Log in again and update the secret.")
    r.raise_for_status()
    return f"urn:li:person:{r.json()['sub']}"


def upload_image(token: str, author: str, png: bytes, headers: dict) -> str:
    """Two-step LinkedIn image upload. Returns the image URN (urn:li:image:...)."""
    r = requests.post(
        "https://api.linkedin.com/rest/images?action=initializeUpload",
        json={"initializeUploadRequest": {"owner": author}},
        headers=headers, timeout=30)
    if r.status_code == 426:
        raise VersionInactive(r.text)
    if r.status_code == 401:
        raise TokenExpired("LinkedIn token expired. Log in again and update the secret.")
    if r.status_code not in (200, 201):
        raise RuntimeError(f"image init failed ({r.status_code}): {r.text}")
    value = r.json()["value"]
    up = requests.put(value["uploadUrl"], data=png, timeout=90,
                      headers={"Authorization": f"Bearer {token}",
                               "Content-Type": "application/octet-stream"})
    if up.status_code not in (200, 201):
        raise RuntimeError(f"image upload failed ({up.status_code}): {up.text[:200]}")
    return value["image"]


class VersionInactive(Exception):
    pass


def publish(token: str, author: str, text: str, image=None) -> str:
    """image = (png_bytes, alt_text, title) or None. A failed image never blocks the post."""
    payload = {
        "author": author,
        "commentary": escape_commentary(text),
        "visibility": VISIBILITY,
        "distribution": {"feedDistribution": "MAIN_FEED",
                         "targetEntities": [], "thirdPartyDistributionChannels": []},
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }
    versions = []
    for v in [os.getenv("LINKEDIN_API_VERSION", "202609")] + recent_versions():
        if v not in versions:
            versions.append(v)
    image_urn = None
    last = None
    for v in versions:
        headers = {"Authorization": f"Bearer {token}",
                   "Content-Type": "application/json",
                   "X-Restli-Protocol-Version": "2.0.0",
                   "LinkedIn-Version": v}
        if image and not image_urn:
            try:
                image_urn = upload_image(token, author, image[0], headers)
                print("Image uploaded:", image_urn)
            except VersionInactive as e:
                last = e
                continue
            except TokenExpired:
                raise
            except Exception as e:
                print(f"WARNING: image skipped, posting text only ({e})")
                image = None
        body = dict(payload)
        if image_urn:
            body["content"] = {"media": {"title": image[2][:200], "id": image_urn,
                                         "altText": image[1][:4000]}}
        r = requests.post("https://api.linkedin.com/rest/posts", json=body,
                          headers=headers, timeout=30)
        if r.status_code == 426:
            last = r
            continue
        if r.status_code == 201:
            return r.headers.get("x-restli-id", "")
        if r.status_code == 401:
            raise TokenExpired("LinkedIn token expired. Log in again and update the secret.")
        raise RuntimeError(f"LinkedIn publish failed ({r.status_code}): {r.text}")
    raise RuntimeError(f"No active LinkedIn API version. Last: {getattr(last, 'text', last) or 'n/a'}")


# ------------------------------------------------------------ Schedule ----
def load_rows() -> list:
    if not os.path.exists(SCHEDULE_FILE):
        sys.exit(f"{SCHEDULE_FILE} not found")
    with open(SCHEDULE_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in FIELDS:
            r[k] = (r.get(k) or "").strip()
    return rows


def save_rows(rows: list):
    with open(SCHEDULE_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)


def main() -> int:
    rows = load_rows()
    now = datetime.now(TZ)
    target, changed = None, False

    for r in rows:
        if r["status"]:
            continue
        try:
            when = datetime.strptime(r["datetime"], "%Y-%m-%d %H:%M").replace(tzinfo=TZ)
        except ValueError:
            r["status"] = "error: bad datetime (use YYYY-MM-DD HH:MM)"
            changed = True
            continue
        if when > now:
            continue
        if now - when > timedelta(hours=MAX_LATE_HOURS):
            r["status"] = "missed"
            changed = True
            continue
        target = r
        break

    if not target:
        print(f"[{now:%Y-%m-%d %H:%M}] Nothing due.")
        if changed:
            save_rows(rows)
        return 0

    exit_code = 0
    try:
        client = Groq(api_key=os.environ["GROQ_API_KEY"])
        topic = target["topic"]
        if not topic:
            recent = [r["topic"] for r in rows if r["status"].startswith("posted") and r["topic"]]
            topic = make_topic(client, recent)
            target["topic"] = topic
        print(f"Topic: {topic}")

        text = make_post(client, topic, target["tone"], target["audience"])
        print("---\n" + text + "\n---")

        image = None
        if IMAGE_MODE != "none":
            try:
                image = visuals.build_image(
                    lambda m, t: chat(client, m, t), text, topic, IMAGE_MODE,
                    AUTHOR_NAME, ACCENT_COLOR, PEXELS_API_KEY, IMAGE_LAYOUT)
                print(f"Image ready ({IMAGE_MODE}): {image[2]}")
            except Exception as e:
                print(f"WARNING: image skipped, posting text only ({e})")

        if DRY_RUN:
            if image:
                with open("preview.png", "wb") as f:
                    f.write(image[0])
                print("Saved preview.png")
            print("DRY_RUN=1: not publishing.")
            return 0

        token = os.environ["LINKEDIN_ACCESS_TOKEN"]
        urn = publish(token, member_urn(token), text, image)
        target["status"] = f"posted {now:%Y-%m-%d %H:%M}"
        target["post_url"] = f"https://www.linkedin.com/feed/update/{urn}/" if urn else ""
        print("Published:", target["post_url"])
    except TokenExpired as e:
        target["status"] = ""  # keep pending; will post after the token is renewed
        print(f"ERROR: {e}")
        exit_code = 1
    except Exception as e:
        target["status"] = f"error: {str(e)[:150].replace(chr(10), ' ')}"
        print(f"ERROR: {e}")
        exit_code = 1
    finally:
        if not DRY_RUN:
            save_rows(rows)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
