import os
import secrets
from urllib.parse import urlencode

import requests
import streamlit as st
from groq import Groq

st.set_page_config(page_title="LinkedIn Post Agent", page_icon="💼", layout="wide")

LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_POST_URL = "https://api.linkedin.com/rest/posts"

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
DEFAULT_LINKEDIN_VERSION = os.getenv("LINKEDIN_VERSION", "202609")


def get_secret(name: str, default: str = "") -> str:
    """Read Streamlit secrets first, then environment variables."""
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return str(value or os.getenv(name, default))


def generate_post(
    api_key: str,
    model: str,
    topic: str,
    audience: str,
    goal: str,
    tone: str,
    length: str,
    call_to_action: str,
    hashtags: bool,
    extra_context: str,
) -> str:
    client = Groq(api_key=api_key)

    hashtag_instruction = (
        "Add 3 to 5 relevant hashtags at the end."
        if hashtags
        else "Do not add hashtags."
    )
    prompt = f"""
Create one polished LinkedIn post.

Topic: {topic or "Choose a useful professional topic based on the context"}
Target audience: {audience}
Purpose: {goal}
Tone: {tone}
Length: {length}
Call to action: {call_to_action or "Use a natural, relevant closing question or invitation."}
Additional context: {extra_context or "None"}
Hashtags: {hashtag_instruction}

Writing requirements:
- Write in a natural, credible human voice.
- Start with a strong but not clickbait opening.
- Use short paragraphs and readable spacing.
- Make the post useful, specific, and engaging.
- Avoid fabricated statistics, claims, quotes, and personal experiences.
- Do not mention that an AI wrote the post.
- Return only the post text, with no title or explanation.
"""
    result = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert LinkedIn content strategist and editor. "
                    "Write authentic professional posts. Never invent facts or "
                    "pretend the user personally experienced something."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.75,
        max_tokens=1200,
    )
    return result.choices[0].message.content.strip()


def exchange_code_for_token(
    code: str, client_id: str, client_secret: str, redirect_uri: str
) -> dict:
    response = requests.post(
        LINKEDIN_TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def get_linkedin_member(access_token: str) -> dict:
    response = requests.get(
        LINKEDIN_USERINFO_URL,
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def publish_post(
    access_token: str, author_urn: str, commentary: str, api_version: str
) -> requests.Response:
    payload = {
        "author": author_urn,
        "commentary": commentary,
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }
    return requests.post(
        LINKEDIN_POST_URL,
        json=payload,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "Linkedin-Version": api_version,
            "X-Restli-Protocol-Version": "2.0.0",
        },
        timeout=45,
    )


# Session defaults
for key, value in {
    "linkedin_token": None,
    "linkedin_member": None,
    "oauth_state": None,
    "draft": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = value

st.title("💼 LinkedIn Post Agent")
st.caption("Generate professional posts with Groq, review them, and publish to your LinkedIn profile.")

with st.sidebar:
    st.header("API configuration")
    groq_key = st.text_input(
        "Groq API key",
        value=get_secret("GROQ_API_KEY"),
        type="password",
        help="Create a key in the Groq Console. It is not saved by this app.",
    )
    groq_model = st.text_input("Groq model", value=DEFAULT_MODEL)

    st.divider()
    st.subheader("LinkedIn OAuth")
    linkedin_client_id = st.text_input(
        "LinkedIn Client ID", value=get_secret("LINKEDIN_CLIENT_ID")
    )
    linkedin_client_secret = st.text_input(
        "LinkedIn Client Secret",
        value=get_secret("LINKEDIN_CLIENT_SECRET"),
        type="password",
    )
    redirect_uri = st.text_input(
        "OAuth Redirect URI",
        value=get_secret("LINKEDIN_REDIRECT_URI", "http://localhost:8501"),
        help="This exact URL must be registered in your LinkedIn app.",
    )
    linkedin_version = st.text_input(
        "LinkedIn API version (YYYYMM)", value=DEFAULT_LINKEDIN_VERSION
    )

    if st.session_state.linkedin_member:
        member = st.session_state.linkedin_member
        st.success(
            "Connected as "
            + (member.get("name") or member.get("given_name") or "LinkedIn member")
        )
        if st.button("Disconnect LinkedIn"):
            st.session_state.linkedin_token = None
            st.session_state.linkedin_member = None
            st.rerun()
    else:
        st.info("LinkedIn is not connected.")
        if st.button("Connect LinkedIn", type="primary", use_container_width=True):
            if not all([linkedin_client_id, linkedin_client_secret, redirect_uri]):
                st.error("Enter the LinkedIn Client ID, Client Secret, and Redirect URI.")
            else:
                state = secrets.token_urlsafe(24)
                st.session_state.oauth_state = state
                params = {
                    "response_type": "code",
                    "client_id": linkedin_client_id,
                    "redirect_uri": redirect_uri,
                    "state": state,
                    "scope": "openid profile w_member_social",
                }
                st.markdown(
                    f'<meta http-equiv="refresh" content="0;url={LINKEDIN_AUTH_URL}?{urlencode(params)}">',
                    unsafe_allow_html=True,
                )
                st.link_button(
                    "Continue to LinkedIn",
                    f"{LINKEDIN_AUTH_URL}?{urlencode(params)}",
                    use_container_width=True,
                )

# OAuth callback handling. LinkedIn redirects back to the configured app URL.
query_params = st.query_params
auth_code = query_params.get("code")
returned_state = query_params.get("state")
oauth_error = query_params.get("error")

if oauth_error:
    st.error(f"LinkedIn authorization failed: {oauth_error}")
elif auth_code:
    if not st.session_state.oauth_state or returned_state != st.session_state.oauth_state:
        st.error("OAuth state validation failed. Please connect to LinkedIn again.")
    elif not st.session_state.linkedin_token:
        if not all([linkedin_client_id, linkedin_client_secret, redirect_uri]):
            st.error("OAuth credentials are missing. Enter them in the sidebar and reconnect.")
        else:
            try:
                token_data = exchange_code_for_token(
                    auth_code, linkedin_client_id, linkedin_client_secret, redirect_uri
                )
                access_token = token_data["access_token"]
                member_data = get_linkedin_member(access_token)
                member_id = member_data.get("sub")
                if not member_id:
                    raise ValueError("LinkedIn user-info response did not include a member ID.")
                st.session_state.linkedin_token = access_token
                st.session_state.linkedin_member = {
                    **member_data,
                    "author_urn": f"urn:li:person:{member_id}",
                }
                st.session_state.oauth_state = None
                st.query_params.clear()
                st.success("LinkedIn account connected successfully.")
                st.rerun()
            except (requests.RequestException, KeyError, ValueError) as exc:
                st.error(f"Could not complete LinkedIn sign-in: {exc}")

left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.subheader("1. Create your post")
    topic = st.text_input(
        "Post topic",
        placeholder="e.g. Lessons learned from implementing customer support automation",
    )
    audience = st.selectbox(
        "Target audience",
        [
            "Professionals and business leaders",
            "IT and technology professionals",
            "Customers and clients",
            "Managers and team leaders",
            "Entrepreneurs and founders",
            "Students and fresh graduates",
            "Other / general LinkedIn audience",
        ],
    )
    goal = st.selectbox(
        "Post objective",
        [
            "Share knowledge and practical insights",
            "Build personal brand",
            "Educate the audience",
            "Share a professional achievement",
            "Promote a product or service",
            "Start a discussion and encourage engagement",
            "Announce company news or an update",
        ],
    )
    tone = st.selectbox(
        "Writing tone",
        ["Professional", "Conversational", "Thought leadership", "Inspirational", "Educational", "Friendly"],
    )
    length = st.select_slider(
        "Post length",
        options=["Short (under 100 words)", "Medium (100–180 words)", "Long (180–280 words)"],
        value="Medium (100–180 words)",
    )
    call_to_action = st.text_input(
        "Call to action (optional)",
        placeholder="e.g. What has worked for your team?",
    )
    extra_context = st.text_area(
        "Extra details or points to include (optional)",
        placeholder="Add facts, project details, key messages, or context. Avoid sharing confidential information.",
        height=110,
    )
    add_hashtags = st.checkbox("Add relevant hashtags", value=True)

    if st.button("✨ Generate LinkedIn Post", type="primary", use_container_width=True):
        if not groq_key:
            st.error("Enter your Groq API key in the sidebar.")
        else:
            try:
                with st.spinner("Writing your LinkedIn post..."):
                    st.session_state.draft = generate_post(
                        groq_key,
                        groq_model,
                        topic,
                        audience,
                        goal,
                        tone,
                        length,
                        call_to_action,
                        add_hashtags,
                        extra_context,
                    )
                st.success("Your draft is ready. Review and edit it before publishing.")
            except Exception as exc:
                st.error(f"Post generation failed: {exc}")

with right:
    st.subheader("2. Preview and edit")
    st.caption("The text below is editable. Nothing is published until you press Publish.")
    st.session_state.draft = st.text_area(
        "LinkedIn post text",
        value=st.session_state.draft,
        height=390,
        placeholder="Your generated post will appear here. You can also write or paste your own post.",
        label_visibility="collapsed",
    )
    st.caption(f"Characters: {len(st.session_state.draft)}")
    st.caption(f"Words: {len(st.session_state.draft.split())}")

    connected = bool(st.session_state.linkedin_token and st.session_state.linkedin_member)
    if not connected:
        st.warning("Connect your LinkedIn account in the sidebar before publishing.")
    if st.button(
        "🚀 Publish to LinkedIn",
        type="primary",
        use_container_width=True,
        disabled=(not connected or not st.session_state.draft.strip()),
    ):
        if not linkedin_version.isdigit() or len(linkedin_version) != 6:
            st.error("LinkedIn API version must use YYYYMM format, for example 202609.")
        else:
            try:
                with st.spinner("Publishing to LinkedIn..."):
                    response = publish_post(
                        st.session_state.linkedin_token,
                        st.session_state.linkedin_member["author_urn"],
                        st.session_state.draft.strip(),
                        linkedin_version,
                    )
                if response.status_code in (200, 201):
                    post_id = response.headers.get("x-restli-id", "Created (post ID not returned)")
                    st.success("Your LinkedIn post was published successfully.")
                    st.code(post_id)
                else:
                    st.error(f"LinkedIn returned HTTP {response.status_code}.")
                    try:
                        st.json(response.json())
                    except ValueError:
                        st.code(response.text)
            except requests.RequestException as exc:
                st.error(f"Publishing request failed: {exc}")

st.divider()
st.caption(
    "Security note: This starter app keeps the LinkedIn access token in Streamlit session state "
    "and does not store it in a database. Use HTTPS in deployment, keep API secrets out of source "
    "control, and configure the exact OAuth redirect URL in your LinkedIn Developer app."
)
st.caption(
    "This version publishes text-only posts to a personal LinkedIn profile. "
    "Company-page publishing and image/video uploads are not included."
)
