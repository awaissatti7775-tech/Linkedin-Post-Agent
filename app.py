"""
LinkedIn Post Agent
-------------------
Streamlit app that uses Groq to write LinkedIn posts and the LinkedIn REST API
(OAuth 2.0 + Posts API) to publish them.

Modes
  * Review mode : generate -> edit -> preview -> publish
  * Auto mode   : one click = pick topic -> generate -> publish
"""

import hashlib
import hmac
import random
import re
import secrets as pysecrets
import time
from datetime import datetime
from urllib.parse import urlencode

import requests
import streamlit as st
from groq import Groq, NotFoundError

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
st.set_page_config(page_title="LinkedIn Post Agent", page_icon="💼", layout="wide")

LI_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LI_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LI_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LI_POSTS_URL = "https://api.linkedin.com/rest/posts"
LI_SCOPES = "openid profile w_member_social"
MAX_POST_CHARS = 3000

# Tried in order if the configured GROQ_MODEL is missing or retired.
FALLBACK_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
]

TONES = [
    "Professional",
    "Conversational",
    "Inspirational",
    "Storytelling",
    "Thought leadership",
    "Humorous (light)",
    "Educational",
    "Bold / contrarian",
]
LENGTHS = {
    "Short (~400 chars)": 400,
    "Medium (~900 chars)": 900,
    "Long (~1,600 chars)": 1600,
}


def cfg(key: str, default=None):
    """Read a value from .streamlit/secrets.toml."""
    try:
        return st.secrets[key]
    except Exception:
        return default


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
defaults = {
    "access_token": cfg("LINKEDIN_ACCESS_TOKEN"),
    "member_urn": None,
    "member_name": None,
    "draft": "",
    "history": [],
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)


# --------------------------------------------------------------------------
# OAuth helpers (state is HMAC-signed because Streamlit loses session_state
# when LinkedIn redirects back to the app)
# --------------------------------------------------------------------------
def make_state() -> str:
    ts = str(int(time.time()))
    nonce = pysecrets.token_urlsafe(8)
    payload = f"{ts}.{nonce}"
    sig = hmac.new(
        cfg("LINKEDIN_CLIENT_SECRET", "").encode(), payload.encode(), hashlib.sha256
    ).hexdigest()[:24]
    return f"{payload}.{sig}"


def verify_state(state: str, max_age: int = 600) -> bool:
    try:
        ts, nonce, sig = state.split(".")
        payload = f"{ts}.{nonce}"
        expected = hmac.new(
            cfg("LINKEDIN_CLIENT_SECRET", "").encode(), payload.encode(), hashlib.sha256
        ).hexdigest()[:24]
        return hmac.compare_digest(sig, expected) and (time.time() - int(ts)) < max_age
    except Exception:
        return False


def build_login_url() -> str:
    params = {
        "response_type": "code",
        "client_id": cfg("LINKEDIN_CLIENT_ID"),
        "redirect_uri": cfg("LINKEDIN_REDIRECT_URI"),
        "state": make_state(),
        "scope": LI_SCOPES,
    }
    return f"{LI_AUTH_URL}?{urlencode(params)}"


def exchange_code_for_token(code: str) -> str:
    resp = requests.post(
        LI_TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "client_id": cfg("LINKEDIN_CLIENT_ID"),
            "client_secret": cfg("LINKEDIN_CLIENT_SECRET"),
            "redirect_uri": cfg("LINKEDIN_REDIRECT_URI"),
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Token exchange failed ({resp.status_code}): {resp.text}")
    return resp.json()["access_token"]


def fetch_member_profile(token: str) -> dict:
    resp = requests.get(
        LI_USERINFO_URL, headers={"Authorization": f"Bearer {token}"}, timeout=30
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Could not read profile ({resp.status_code}): {resp.text}")
    return resp.json()


def handle_oauth_callback():
    """Runs when LinkedIn redirects back with ?code=...&state=..."""
    qp = st.query_params
    if "error" in qp:
        st.error(f"LinkedIn login error: {qp.get('error_description', qp['error'])}")
        st.query_params.clear()
        return
    if "code" in qp:
        if not verify_state(qp.get("state", "")):
            st.error("Invalid or expired OAuth state. Please log in again.")
            st.query_params.clear()
            return
        try:
            token = exchange_code_for_token(qp["code"])
            st.session_state.access_token = token
        except Exception as e:
            st.error(str(e))
        finally:
            st.query_params.clear()


def ensure_member():
    """Load the member URN for the current token (cached in session)."""
    if st.session_state.access_token and not st.session_state.member_urn:
        try:
            info = fetch_member_profile(st.session_state.access_token)
            st.session_state.member_urn = f"urn:li:person:{info['sub']}"
            st.session_state.member_name = info.get("name", "LinkedIn member")
        except Exception as e:
            st.session_state.access_token = None
            st.error(f"{e}\n\nYour token may be expired. Please log in again.")


# --------------------------------------------------------------------------
# Groq: post generation
# --------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an expert LinkedIn ghostwriter.
Write ONE ready-to-publish LinkedIn post.

Rules:
- Start with a strong hook in the first line (it shows before "see more").
- Use short paragraphs and blank lines for readability.
- Plain text only. NO markdown (no **bold**, no # headings, no bullet syntax other than "•" or "-").
- Be specific and concrete. Avoid clichés like "I'm thrilled to announce" and generic filler.
- Never invent statistics, quotes, or personal facts. If you lack facts, write from a general-insight perspective.
- Output ONLY the post text. No preface, no explanation, no surrounding quotes."""


def generate_post(topic, tone, audience, length_label, language, hashtags, emojis,
                  cta, extra) -> str:
    api_key = cfg("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY missing in .streamlit/secrets.toml")

    client = Groq(api_key=api_key)
    target = LENGTHS[length_label]
    user_prompt = (
        f"Topic: {topic}\n"
        f"Tone: {tone}\n"
        f"Target audience: {audience or 'General professional audience'}\n"
        f"Language: {language}\n"
        f"Target length: about {target} characters (hard max {MAX_POST_CHARS}).\n"
        f"Hashtags: add exactly {hashtags} relevant hashtags at the end.\n"
        f"Emojis: {'use a few, sparingly' if emojis else 'do not use any emojis'}.\n"
        f"Call to action: {'end with a short question or CTA that invites comments' if cta else 'no explicit CTA'}.\n"
        f"Extra instructions: {extra or 'none'}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    # Try the remembered/configured model first, then fall back if Groq has
    # retired it (404 model_not_found).
    candidates = []
    for m in [st.session_state.get("groq_model"), cfg("GROQ_MODEL")] + FALLBACK_MODELS:
        if m and m not in candidates:
            candidates.append(m)

    last_error = None
    for model in candidates:
        try:
            kwargs = {}
            if model.startswith("openai/gpt-oss"):
                # Reasoning models spend tokens thinking; keep it light.
                kwargs["extra_body"] = {"reasoning_effort": "low"}
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.8,
                max_tokens=4000,
                **kwargs,
            )
            text = (completion.choices[0].message.content or "").strip()
            if not text:
                last_error = RuntimeError(f"Model {model} returned an empty reply.")
                continue
            st.session_state.groq_model = model  # remember what worked
            return clean_post(text)
        except NotFoundError as e:
            last_error = e
            continue
    raise RuntimeError(
        "No working Groq model found. Check console.groq.com/docs/models and set "
        f"GROQ_MODEL in secrets. Last error: {last_error}"
    )


def clean_post(text: str) -> str:
    """Strip markdown / quotes the model may add; enforce LinkedIn's limit."""
    text = text.strip().strip('"').strip()
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)      # **bold**
    text = re.sub(r"(?m)^#{1,6}\s+", "", text)        # markdown headings
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text[:MAX_POST_CHARS]


# --------------------------------------------------------------------------
# LinkedIn: publishing (Posts API)
# --------------------------------------------------------------------------
# LinkedIn's "little text" format treats these characters as reserved; an
# unescaped "(" etc. can silently truncate a post. "#" is left alone so
# hashtags still work.
_RESERVED = r"\|{}@[]()<>*_~"


def escape_commentary(text: str) -> str:
    return "".join("\\" + c if c in _RESERVED else c for c in text)


def publish_to_linkedin(text: str, visibility: str = "PUBLIC") -> str:
    token = st.session_state.access_token
    author = st.session_state.member_urn
    if not token or not author:
        raise RuntimeError("Not connected to LinkedIn.")

    payload = {
        "author": author,
        "commentary": escape_commentary(text),
        "visibility": visibility,
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }
    # LinkedIn retires each API version after ~1 year (HTTP 426 NONEXISTENT_VERSION).
    # Try the remembered/configured version first, then recent monthly versions.
    versions = []
    for v in [st.session_state.get("li_version"), cfg("LINKEDIN_API_VERSION")] + recent_versions():
        if v and str(v) not in versions:
            versions.append(str(v))

    last_resp = None
    for version in versions:
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-Restli-Protocol-Version": "2.0.0",
            "LinkedIn-Version": version,
        }
        resp = requests.post(LI_POSTS_URL, json=payload, headers=headers, timeout=30)
        if resp.status_code == 426:  # version not active -> try the next one
            last_resp = resp
            continue
        if resp.status_code == 201:
            st.session_state.li_version = version
            return resp.headers.get("x-restli-id", "")
        if resp.status_code == 401:
            st.session_state.access_token = None
            st.session_state.member_urn = None
            raise RuntimeError("LinkedIn token expired or invalid. Please log in again.")
        raise RuntimeError(f"LinkedIn publish failed ({resp.status_code}): {resp.text}")

    raise RuntimeError(
        "No active LinkedIn API version found. Set LINKEDIN_API_VERSION in secrets to a "
        f"current YYYYMM version. Last response: {last_resp.text if last_resp else 'n/a'}"
    )


def recent_versions(n: int = 8) -> list:
    """Monthly version strings (YYYYMM), newest first, starting last month."""
    now = datetime.now()
    y, m = now.year, now.month
    out = []
    for _ in range(n):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        out.append(f"{y}{m:02d}")
    return out


def post_url(post_urn: str) -> str:
    return f"https://www.linkedin.com/feed/update/{post_urn}/" if post_urn else ""


def log_history(text: str, post_urn: str):
    st.session_state.history.insert(
        0, {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "text": text,
            "urn": post_urn}
    )


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
handle_oauth_callback()
ensure_member()

st.title("💼 LinkedIn Post Agent")
st.caption("Generate posts with Groq and publish them to LinkedIn automatically.")

# ---- Sidebar: connection status ------------------------------------------
with st.sidebar:
    st.header("🔗 LinkedIn connection")
    missing = [k for k in ("GROQ_API_KEY", "LINKEDIN_CLIENT_ID",
                           "LINKEDIN_CLIENT_SECRET", "LINKEDIN_REDIRECT_URI")
               if not cfg(k)]
    if missing:
        st.error("Missing secrets: " + ", ".join(missing))

    if st.session_state.member_urn:
        st.success(f"Connected as **{st.session_state.member_name}**")
        if st.button("Log out"):
            st.session_state.access_token = None
            st.session_state.member_urn = None
            st.session_state.member_name = None
            st.rerun()
        with st.expander("Save token (valid ~60 days)"):
            st.caption("Paste into secrets.toml as LINKEDIN_ACCESS_TOKEN to skip login.")
            st.code(st.session_state.access_token, language=None)
    elif not missing:
        st.info("Not connected.")
        st.link_button("Log in with LinkedIn", build_login_url(), type="primary")

    st.divider()
    visibility = st.selectbox("Post visibility", ["PUBLIC", "CONNECTIONS"])

connected = bool(st.session_state.member_urn)

tab_review, tab_auto, tab_history = st.tabs(
    ["✍️ Create & review", "🤖 Auto-post", "🕘 History"]
)

# ---- Tab 1: manual review flow -------------------------------------------
with tab_review:
    left, right = st.columns(2)

    with left:
        st.subheader("Inputs")
        topic = st.text_area("Topic / idea", height=90,
                             placeholder="e.g. Why code reviews make teams faster")
        c1, c2 = st.columns(2)
        tone = c1.selectbox("Tone", TONES, key="tone_r")
        length_label = c2.selectbox("Length", list(LENGTHS), index=1, key="len_r")
        audience = st.text_input("Target audience (optional)",
                                 placeholder="e.g. engineering managers")
        c3, c4 = st.columns(2)
        language = c3.text_input("Language", "English", key="lang_r")
        hashtags = c4.slider("Hashtags", 0, 8, 3, key="hash_r")
        c5, c6 = st.columns(2)
        emojis = c5.toggle("Use emojis", True, key="emo_r")
        cta = c6.toggle("Add call-to-action", True, key="cta_r")
        extra = st.text_area("Extra instructions (optional)", height=70, key="extra_r")

        if st.button("✨ Generate post", type="primary", disabled=not topic.strip()):
            with st.spinner("Writing with Groq..."):
                try:
                    st.session_state.draft = generate_post(
                        topic, tone, audience, length_label, language,
                        hashtags, emojis, cta, extra)
                except Exception as e:
                    st.error(f"Generation failed: {e}")

    with right:
        st.subheader("Edit & preview")
        st.text_area("Draft (editable)", key="draft", height=320)
        n = len(st.session_state.draft)
        st.caption(f"{n} / {MAX_POST_CHARS} characters")
        if n > MAX_POST_CHARS:
            st.error("Over LinkedIn's 3,000 character limit.")

        if st.session_state.draft.strip():
            with st.container(border=True):
                st.markdown(f"**{st.session_state.member_name or 'You'}**  \n"
                            f"<small>Just now · 🌐 {visibility.title()}</small>",
                            unsafe_allow_html=True)
                st.text(st.session_state.draft)

        confirm = st.checkbox("I reviewed this post and want to publish it")
        if st.button("🚀 Publish to LinkedIn",
                     disabled=not (connected and confirm
                                   and st.session_state.draft.strip()
                                   and n <= MAX_POST_CHARS)):
            with st.spinner("Publishing..."):
                try:
                    urn = publish_to_linkedin(st.session_state.draft, visibility)
                    log_history(st.session_state.draft, urn)
                    st.success("Published!")
                    if urn:
                        st.link_button("View on LinkedIn", post_url(urn))
                except Exception as e:
                    st.error(str(e))
        if not connected:
            st.caption("Log in with LinkedIn (sidebar) to enable publishing.")

# ---- Tab 2: fully automatic ----------------------------------------------
with tab_auto:
    st.subheader("One-click: generate and publish")
    st.warning("This publishes immediately with no review step. "
               "Use topics and settings you trust.")

    topics_raw = st.text_area(
        "Topic pool (one per line, a random one is used each run)", height=140,
        placeholder="Lessons from my first year as a team lead\n"
                    "3 mistakes juniors make in code reviews\n"
                    "Why documentation is a career skill")
    a1, a2 = st.columns(2)
    a_tone = a1.selectbox("Tone", TONES, key="tone_a")
    a_len = a2.selectbox("Length", list(LENGTHS), index=1, key="len_a")
    a_aud = st.text_input("Target audience (optional)", key="aud_a")
    a3, a4, a5, a6 = st.columns(4)
    a_lang = a3.text_input("Language", "English", key="lang_a")
    a_hash = a4.slider("Hashtags", 0, 8, 3, key="hash_a")
    a_emo = a5.toggle("Emojis", True, key="emo_a")
    a_cta = a6.toggle("CTA", True, key="cta_a")
    a_extra = st.text_area("Extra instructions (optional)", height=70, key="extra_a")

    topics = [t.strip() for t in topics_raw.splitlines() if t.strip()]
    ack = st.checkbox("I understand this will post to my LinkedIn immediately")

    if st.button("🤖 Generate & Publish now", type="primary",
                 disabled=not (connected and topics and ack)):
        chosen = random.choice(topics)
        with st.status(f"Topic: {chosen}", expanded=True) as status:
            try:
                st.write("Generating post with Groq...")
                text = generate_post(chosen, a_tone, a_aud, a_len, a_lang,
                                     a_hash, a_emo, a_cta, a_extra)
                st.write("Publishing to LinkedIn...")
                urn = publish_to_linkedin(text, visibility)
                log_history(text, urn)
                status.update(label="Published ✅", state="complete")
                st.text(text)
                if urn:
                    st.link_button("View on LinkedIn", post_url(urn))
            except Exception as e:
                status.update(label="Failed ❌", state="error")
                st.error(str(e))
    if not connected:
        st.caption("Log in with LinkedIn (sidebar) first.")

# ---- Tab 3: history -------------------------------------------------------
with tab_history:
    if not st.session_state.history:
        st.info("Nothing published in this session yet.")
    for item in st.session_state.history:
        with st.container(border=True):
            st.caption(item["time"])
            st.text(item["text"])
            if item["urn"]:
                st.link_button("Open post", post_url(item["urn"]),
                               key=f"h_{item['urn']}")
