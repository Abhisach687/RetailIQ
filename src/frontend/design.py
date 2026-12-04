"""Theme-aware layout helpers shared by RetailIQ's Streamlit pages."""

from html import escape

import streamlit as st


def styles():
    """Use Streamlit theme variables so the same layout works in light and dark mode."""
    st.markdown(
        """<style>
    .block-container{max-width:1480px;padding-top:2rem;padding-bottom:4rem}
    [data-testid="stSidebar"]{border-right:1px solid color-mix(in srgb,var(--text-color) 12%,transparent)}
    [data-testid="stSidebarContent"]{padding-top:1.1rem}
    h1,h2,h3{letter-spacing:-.035em;line-height:1.18}
    h2{margin-top:1.6rem}
    .brand{display:flex;align-items:center;gap:10px;font-size:27px;font-weight:790;letter-spacing:-1.2px}
    .mark{width:25px;height:25px;display:inline-block;border-radius:8px;background:
      linear-gradient(138deg,#39c5b5 0 34%,transparent 35% 43%,#a48bff 44% 67%,transparent 68% 76%,#f3a268 77%)}
    .banner{position:relative;isolation:isolate;overflow:hidden;background:linear-gradient(112deg,#172943,#413b76 59%,#12626b);
      color:#fbfdff;border:1px solid #7e86bb;border-radius:20px;padding:clamp(22px,3vw,36px);margin:0 0 18px}
    .banner:after{content:"";z-index:-1;position:absolute;inset:-55% -10% -145% 64%;transform:rotate(-24deg);
      background:repeating-linear-gradient(90deg,transparent 0 19px,#dbe2ff24 20px 22px,transparent 23px 34px)}
    .banner h1{color:#fff;font-weight:740;padding:0!important;max-width:100%;font-size:clamp(1.8rem,2.8vw,2.75rem);margin:0;text-wrap:pretty}
    .banner p{color:#e4ebfb;max-width:850px;font-size:1rem;line-height:1.58;margin:10px 0 0}
    .banner small{display:block;font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:#9ff0e3;font-weight:740;margin-bottom:10px}
    .banner .banner-tag{display:inline-flex;margin-top:18px;border:1px solid #d5e4ff50;border-radius:999px;padding:5px 10px;
      color:#eef5ff;font-size:12px;background:#ffffff12}
    [data-testid="stMetric"]{padding:15px 18px;border:1px solid color-mix(in srgb,var(--text-color) 14%,transparent);
      border-top:3px solid #8c7be5;border-radius:13px;background:color-mix(in srgb,#8c7be5 8%,var(--secondary-background-color))}
    [data-testid="stMetricValue"]{font-variant-numeric:tabular-nums}
    [data-testid="stMetricLabel"]{font-weight:560}
    [data-testid="stSidebar"] [role="radiogroup"] label{border-radius:9px;padding:5px 9px}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:color-mix(in srgb,#8e7de0 19%,transparent)}
    [data-testid="stChatMessage"]{border:1px solid color-mix(in srgb,var(--text-color) 14%,transparent);border-radius:14px}
    [data-testid="stVerticalBlockBorderWrapper"]{border-radius:14px}
    .eyebrow{font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;font-weight:740;opacity:.72;margin-bottom:.35rem}
    .phase-note{padding:13px 16px;border-left:3px solid #8c7be5;border-radius:0 10px 10px 0;
      background:color-mix(in srgb,#8c7be5 9%,var(--secondary-background-color));margin:.5rem 0 1rem}
    .step-card{height:100%;padding:15px 17px;border-radius:13px;border:1px solid color-mix(in srgb,var(--text-color) 14%,transparent);
      background:var(--secondary-background-color)}
    .step-number{font-size:.74rem;letter-spacing:.12em;text-transform:uppercase;color:#8c7be5;font-weight:750}
    .step-card h3{font-size:1.07rem;margin:.45rem 0}
    .step-card p{font-size:.92rem;line-height:1.52;margin:0;opacity:.86}
    @media(max-width:680px){.block-container{padding:3.4rem 1rem 4rem}.banner:after{opacity:.42}.step-card{margin-bottom:.5rem}}
    </style>""",
        unsafe_allow_html=True,
    )


def banner(label, title, summary, tag=None):
    """State the page's question and add a short scope note when useful."""
    tag_markup = f'<span class="banner-tag">{escape(tag)}</span>' if tag else ""
    st.markdown(
        f'<header class="banner"><small>{escape(label)}</small><h1>{escape(title)}</h1>'
        f'<p>{escape(summary)}</p>{tag_markup}</header>',
        unsafe_allow_html=True,
    )


def step(number, title, description):
    """Render one compact step in an analysis workflow."""
    st.markdown(
        f'<div class="step-card"><span class="step-number">{escape(number)}</span>'
        f'<h3>{escape(title)}</h3><p>{escape(description)}</p></div>',
        unsafe_allow_html=True,
    )
