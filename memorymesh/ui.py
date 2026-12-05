"""Visual system for the MemoryMesh Streamlit application."""
from __future__ import annotations

import streamlit as st


CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root {
  --mm-bg: #07110f;
  --mm-panel: rgba(16, 29, 25, .82);
  --mm-panel-strong: #11221d;
  --mm-panel-soft: rgba(22, 43, 35, .68);
  --mm-border: rgba(157, 190, 173, .15);
  --mm-border-strong: rgba(163, 230, 53, .30);
  --mm-text: #edf6f0;
  --mm-muted: #9cb0a5;
  --mm-mint: #6ee7b7;
  --mm-lime: #b5ef5a;
  --mm-cyan: #67d9d0;
  --mm-danger: #fb8b83;
  --mm-shadow: 0 18px 55px rgba(0, 0, 0, .22);
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp {
  background:
    radial-gradient(900px 520px at 82% -8%, rgba(51, 125, 94, .18), transparent 62%),
    radial-gradient(700px 480px at 8% 18%, rgba(48, 109, 95, .12), transparent 60%),
    linear-gradient(145deg, #07110f 0%, #091612 48%, #07100f 100%);
  color: var(--mm-text);
}
section.main > div { padding-top: 1.45rem; }
.block-container { max-width: 1500px; padding: 1.55rem 2.5rem 3rem 2.5rem; }
[data-testid="stHeader"] { background: rgba(7, 17, 15, .72); backdrop-filter: blur(14px); }
[data-testid="stToolbar"] { right: 1rem; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(12, 25, 21, .98), rgba(8, 18, 15, .98));
  border-right: 1px solid var(--mm-border);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.15rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--mm-muted); }
[data-testid="stSidebar"] hr { border-color: var(--mm-border); margin: 1rem 0; }
[data-testid="stSidebar"] .stRadio > div { gap: .34rem; }
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label {
  padding: .56rem .72rem; border: 1px solid transparent; border-radius: 12px;
  transition: background .2s ease, border-color .2s ease, transform .2s ease;
}
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label:hover {
  background: rgba(110, 231, 183, .07); border-color: var(--mm-border); transform: translateX(2px);
}
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label[data-checked="true"] {
  background: linear-gradient(100deg, rgba(181, 239, 90, .13), rgba(110, 231, 183, .07));
  border-color: var(--mm-border-strong);
}
.mm-brand { display:flex; align-items:center; gap:.72rem; margin:.25rem 0 .25rem; }
.mm-brand-mark {
  width: 42px; height: 42px; display:grid; place-items:center; border-radius: 14px;
  background: linear-gradient(145deg, rgba(181,239,90,.20), rgba(110,231,183,.08));
  border: 1px solid rgba(181,239,90,.30); color: var(--mm-lime); font-size: 1.25rem;
  box-shadow: 0 0 28px rgba(110,231,183,.10);
}
.mm-brand-name { font: 700 1.12rem 'Space Grotesk', sans-serif; letter-spacing: -.035em; color: var(--mm-text); }
.mm-brand-sub { color: var(--mm-muted); font-size: .72rem; margin-top: .12rem; }
.mm-side-label { color: #769486; text-transform: uppercase; letter-spacing: .14em; font-size: .64rem; font-weight:700; margin: 1.1rem 0 .45rem; }
.mm-status-card {
  padding: .78rem .88rem; background: rgba(17, 35, 29, .72); border: 1px solid var(--mm-border);
  border-radius: 14px; margin: .45rem 0 .75rem;
}
.mm-status-row { display:flex; align-items:center; justify-content:space-between; gap:.7rem; margin:.22rem 0; font-size:.76rem; }
.mm-status-key { color: var(--mm-muted); }
.mm-status-value { color: var(--mm-text); font-weight:600; }
.mm-dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--mm-mint); margin-right:.38rem; box-shadow:0 0 10px rgba(110,231,183,.55); }
.mm-hero {
  position: relative; overflow:hidden; padding: 1.6rem 1.8rem 1.55rem; margin: .15rem 0 1.55rem;
  border: 1px solid var(--mm-border); border-radius: 22px;
  background: linear-gradient(115deg, rgba(18, 39, 31, .93), rgba(11, 27, 23, .80) 60%, rgba(17, 43, 35, .70));
  box-shadow: var(--mm-shadow); animation: mmEnter .48s cubic-bezier(.2,.8,.2,1) both;
}
.mm-hero:before { content:''; position:absolute; width:300px; height:300px; right:-90px; top:-190px; border-radius:50%; background:rgba(181,239,90,.13); filter:blur(28px); animation:mmPulse 6s ease-in-out infinite alternate; }
.mm-hero:after { content:''; position:absolute; height:1px; left:1.8rem; right:1.8rem; bottom:0; background:linear-gradient(90deg, transparent, rgba(181,239,90,.42), rgba(110,231,183,.26), transparent); }
.mm-hero-top { position:relative; z-index:1; display:flex; justify-content:space-between; align-items:center; gap:1rem; margin-bottom:.7rem; }
.mm-eyebrow { color:var(--mm-lime); text-transform:uppercase; letter-spacing:.16em; font-size:.67rem; font-weight:700; }
.mm-chip { border:1px solid rgba(110,231,183,.25); background:rgba(110,231,183,.08); color:#aaf4d5; border-radius:999px; padding:.28rem .62rem; font-size:.68rem; letter-spacing:.04em; white-space:nowrap; }
.mm-hero h1 { position:relative; z-index:1; font:700 clamp(1.8rem, 3vw, 2.5rem) 'Space Grotesk', sans-serif; letter-spacing:-.055em; margin:0; color:var(--mm-text); }
.mm-hero p { position:relative; z-index:1; color:var(--mm-muted); margin:.48rem 0 0; max-width:850px; font-size:.92rem; line-height:1.55; }
.mm-section { display:flex; align-items:center; gap:.6rem; margin:1.2rem 0 .72rem; color:var(--mm-text); font:600 1.05rem 'Space Grotesk', sans-serif; letter-spacing:-.02em; }
.mm-section:before { content:''; display:block; width:4px; height:17px; border-radius:4px; background:linear-gradient(180deg,var(--mm-lime),var(--mm-mint)); box-shadow:0 0 14px rgba(181,239,90,.28); }
.mm-kicker { color:#7f9d8d; text-transform:uppercase; letter-spacing:.14em; font-size:.64rem; font-weight:700; margin-bottom:.3rem; }
.mm-empty {
  padding:1.4rem 1.2rem; border:1px dashed rgba(157,190,173,.25); border-radius:16px;
  background:rgba(16,29,25,.45); color:var(--mm-muted); text-align:center;
}
.mm-decision {
  border:1px solid var(--mm-border); border-radius:18px; padding:1.1rem 1.25rem;
  background:linear-gradient(130deg, rgba(18,39,31,.84), rgba(12,25,21,.76));
  box-shadow:0 10px 28px rgba(0,0,0,.12); margin:.55rem 0 .9rem;
  animation:mmEnter .36s ease both;
}
.mm-decision-row { display:flex; justify-content:space-between; align-items:center; gap:1rem; flex-wrap:wrap; }
.mm-op { display:inline-flex; align-items:center; gap:.5rem; font:700 1.05rem 'Space Grotesk',sans-serif; letter-spacing:.02em; }
.mm-op-mark { display:inline-grid; place-items:center; width:30px; height:30px; border-radius:10px; background:rgba(181,239,90,.12); color:var(--mm-lime); }
.mm-reason { color:var(--mm-muted); font-size:.76rem; }
.mm-decision-copy { color:#c4d6cc; margin:.65rem 0 0; line-height:1.55; font-size:.89rem; }
.mm-mini-card { border:1px solid var(--mm-border); background:rgba(16,29,25,.66); border-radius:14px; padding:.85rem .95rem; }
.mm-mini-label { color:var(--mm-muted); font-size:.68rem; text-transform:uppercase; letter-spacing:.09em; }
.mm-mini-value { color:var(--mm-text); font:600 1.05rem 'Space Grotesk',sans-serif; margin-top:.25rem; overflow-wrap:anywhere; }
.mm-pill-row { display:flex; flex-wrap:wrap; gap:.4rem; margin:.75rem 0; }
.mm-pill { display:inline-flex; align-items:center; border:1px solid var(--mm-border); background:rgba(132,164,147,.08); color:#c7d9cf; border-radius:999px; padding:.26rem .58rem; font-size:.7rem; }
.mm-answer {
  border:1px solid rgba(110,231,183,.22); border-radius:18px; padding:1.25rem 1.35rem;
  background:linear-gradient(130deg, rgba(18,44,34,.88), rgba(12,28,23,.83));
  box-shadow:0 12px 32px rgba(0,0,0,.14); animation:mmEnter .38s ease both;
}
.mm-answer-label { color:var(--mm-mint); text-transform:uppercase; letter-spacing:.14em; font-size:.67rem; font-weight:700; margin-bottom:.5rem; }
.mm-answer-text { color:#edf7f0; font-size:1.03rem; line-height:1.7; }
.mm-footer-note { color:#728a7d; font-size:.71rem; letter-spacing:.01em; padding-top:.7rem; }
.stButton button, [data-testid="stDownloadButton"] button {
  border-radius:11px; border:1px solid rgba(181,239,90,.28); font-weight:600;
  transition:transform .18s ease, box-shadow .18s ease, filter .18s ease, border-color .18s ease;
}
.stButton button[kind="primary"] { background:linear-gradient(105deg,#a8df55,#71d7ae); color:#102018; border:0; box-shadow:0 7px 20px rgba(123,205,116,.16); }
.stButton button:hover, [data-testid="stDownloadButton"] button:hover { transform:translateY(-1px); box-shadow:0 9px 24px rgba(0,0,0,.22); filter:brightness(1.06); border-color:rgba(181,239,90,.48); }
.stTextArea textarea, .stTextInput input, .stSelectbox [data-baseweb="select"] > div, .stDateInput input {
  background:rgba(11,24,20,.84); border-color:rgba(157,190,173,.22); border-radius:12px; color:var(--mm-text);
}
.stTextArea textarea:focus, .stTextInput input:focus { border-color:rgba(110,231,183,.6); box-shadow:0 0 0 1px rgba(110,231,183,.25); }
.stRadio [role="radiogroup"] { gap:.55rem; }
.stRadio [role="radiogroup"] label { border:1px solid var(--mm-border); border-radius:999px; padding:.38rem .78rem; background:rgba(17,35,29,.52); transition:all .18s ease; }
.stRadio [role="radiogroup"] label:hover { border-color:var(--mm-border-strong); background:rgba(110,231,183,.07); }
[data-testid="stMetric"] { padding:.85rem .95rem; border:1px solid var(--mm-border); border-radius:14px; background:rgba(16,29,25,.70); }
[data-testid="stMetricLabel"] { color:var(--mm-muted); }
[data-testid="stMetricValue"] { font-family:'Space Grotesk',sans-serif; letter-spacing:-.04em; }
[data-testid="stExpander"] { border:1px solid var(--mm-border); border-radius:13px; background:rgba(15,29,24,.45); }
[data-testid="stDataFrame"] { border:1px solid var(--mm-border); border-radius:13px; overflow:hidden; }
[data-testid="stTabs"] [role="tablist"] { gap:.35rem; border-bottom:1px solid var(--mm-border); }
[data-testid="stTabs"] button[role="tab"] { border-radius:10px 10px 0 0; padding:.65rem .9rem; color:var(--mm-muted); }
[data-testid="stTabs"] button[aria-selected="true"] { color:var(--mm-lime); border-bottom-color:var(--mm-lime); }
[data-testid="stAlert"] { border-radius:13px; }
hr { border-color:var(--mm-border); }
@keyframes mmEnter { from { opacity:0; transform:translateY(9px); } to { opacity:1; transform:translateY(0); } }
@keyframes mmPulse { from { transform:translate3d(0,0,0) scale(.94); opacity:.65; } to { transform:translate3d(-18px,18px,0) scale(1.08); opacity:1; } }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation:none !important; transition:none !important; scroll-behavior:auto !important; }
}
@media (max-width: 900px) { .block-container { padding:1rem 1rem 2rem; } .mm-hero { padding:1.2rem; } .mm-hero-top { align-items:flex-start; flex-direction:column; } }
</style>
"""


def inject_styles() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str, chip: str = "MEMORY INTELLIGENCE") -> None:
    st.markdown(
        f"""
        <div class="mm-hero">
          <div class="mm-hero-top">
            <span class="mm-eyebrow">{eyebrow}</span>
            <span class="mm-chip">{chip}</span>
          </div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str) -> None:
    st.markdown(f'<div class="mm-section">{title}</div>', unsafe_allow_html=True)
