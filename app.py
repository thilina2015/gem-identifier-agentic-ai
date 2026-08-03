import streamlit as st
import time
import json
import os
import re
from src.agents import PhysicalIdentifierAgent, MarketValuationAgent, IdentificationPayload, Agent2Response

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="GemAgent AI — Smart Gemstone Identifier & Market Evaluator",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS — DARK MODE GLASSMORPHISM
# ==========================================
st.markdown("""
<style>
:root {
    --primary: #10B981;
    --primary-glow: rgba(16,185,129,0.25);
    --bg-card: #1F2937;
    --text-bright: #F9FAFB;
    --text-muted: #9CA3AF;
    --border-glass: rgba(255,255,255,0.08);
}
.block-container { padding-top:1.5rem; padding-bottom:2rem; }
.header-banner {
    background: linear-gradient(135deg,rgba(16,185,129,0.15) 0%,rgba(31,41,55,0.8) 100%);
    border: 1px solid rgba(16,185,129,0.3);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 2rem;
    box-shadow: 0 8px 32px 0 rgba(0,0,0,0.37);
    backdrop-filter: blur(8px);
}
.header-title {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(90deg,#10B981 0%,#6EE7B7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.header-subtitle { color:var(--text-muted); font-size:1.05rem; margin-top:0.4rem; }
.agent-card {
    background: var(--bg-card);
    border: 1px solid var(--border-glass);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px -5px rgba(0,0,0,0.4);
    transition: all 0.3s ease;
}
.agent-card:hover {
    border-color: rgba(16,185,129,0.4);
    box-shadow: 0 12px 30px -5px var(--primary-glow);
}
.agent-header-1 {
    border-bottom: 2px solid #10B981;
    padding-bottom: 0.75rem;
    margin-bottom: 1.25rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.agent-header-2 {
    border-bottom: 2px solid #3B82F6;
    padding-bottom: 0.75rem;
    margin-bottom: 1.25rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.metric-grid {
    display: grid;
    grid-template-columns: repeat(3,1fr);
    gap: 0.8rem;
    margin-bottom: 1.2rem;
}
.metric-tile {
    background: rgba(14,17,23,0.7);
    border: 1px solid var(--border-glass);
    border-radius: 12px;
    padding: 0.8rem;
    text-align: center;
}
.metric-label { font-size:0.8rem; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.05em; }
.metric-value { font-size:1.3rem; font-weight:700; color:var(--text-bright); margin-top:0.2rem; }
.badge-pill-high {
    background-color: rgba(16,185,129,0.2); color:#10B981;
    border:1px solid #10B981; padding:0.25rem 0.75rem;
    border-radius:9999px; font-weight:700; font-size:0.85rem;
}
.badge-pill-medium {
    background-color: rgba(245,158,11,0.2); color:#F59E0B;
    border:1px solid #F59E0B; padding:0.25rem 0.75rem;
    border-radius:9999px; font-weight:700; font-size:0.85rem;
}
.badge-pill-low {
    background-color: rgba(239,68,68,0.2); color:#EF4444;
    border:1px solid #EF4444; padding:0.25rem 0.75rem;
    border-radius:9999px; font-weight:700; font-size:0.85rem;
}
.valuation-callout {
    background: linear-gradient(135deg,rgba(16,185,129,0.15) 0%,rgba(31,41,55,0.9) 100%);
    border: 1px solid #10B981;
    border-radius: 12px;
    padding: 1.25rem;
    margin-bottom: 1.25rem;
}
.reflection-box {
    background: rgba(239,68,68,0.1);
    border-left: 4px solid #EF4444;
    border-radius: 8px;
    padding: 1rem;
    margin-top: 1rem;
    margin-bottom: 1rem;
}
.reflection-card {
    background: rgba(14,17,23,0.6);
    border: 1px solid rgba(255,255,255,0.05);
    border-radius: 10px;
    padding: 0.9rem;
    margin-bottom: 0.75rem;
}
.stButton>button {
    background: linear-gradient(90deg,#10B981 0%,#059669 100%) !important;
    color: white !important; font-weight:700 !important;
    border: none !important; border-radius:12px !important;
    padding: 0.75rem 1.5rem !important; font-size:1.05rem !important;
    box-shadow: 0 4px 14px 0 rgba(16,185,129,0.39) !important;
    transition: all 0.2s ease-in-out !important; width:100%;
}
.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px 0 rgba(16,185,129,0.6) !important;
}
section[data-testid="stSidebar"] {
    background-color: #1F2937 !important;
    border-right: 1px solid var(--border-glass);
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# SESSION STATE
# ==========================================
if "agent1_output" not in st.session_state:
    st.session_state.agent1_output = None
if "agent2_output" not in st.session_state:
    st.session_state.agent2_output = None

# ==========================================
# INITIALIZE AGENTS
# ==========================================
agent1 = PhysicalIdentifierAgent()
agent2 = MarketValuationAgent()

# ==========================================
# APP HEADER
# ==========================================
st.markdown("""
<div class="header-banner">
    <div style="display:flex;align-items:center;gap:1rem;">
        <span style="font-size:2.8rem;">💎</span>
        <div>
            <h1 class="header-title">GemAgent AI</h1>
            <p class="header-subtitle">Smart Gemstone Identifier &amp; Market Evaluator &bull; Multi-Agent Workflows &amp; Mohs Hardness Reflection RAG</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR — AGENT 1 INPUT FORM
# ==========================================
st.sidebar.markdown("### 🔍 Agent 1 Physical Parameters")
st.sidebar.markdown("Provide measured physical and optical traits for gemstone identification.")

with st.sidebar.form(key="gem_input_form"):
    shape = st.selectbox(
        "Gemstone Cut / Shape",
        options=["Oval", "Round", "Cushion", "Emerald Cut", "Pear", "Marquise", "Heart", "Rough/Uncut"],
        index=0
    )
    primary_color = st.selectbox(
        "Primary Color",
        options=[
            "Royal Blue", "Cornflower Blue", "Pigeon Blood Red", "Padparadscha Pink-Orange",
            "Emerald Green", "Canary Yellow", "Teal Green", "Cobalt Blue",
            "Purple / Violet", "Colorless / White", "Deep Red", "Olive Green"
        ],
        index=0
    )
    secondary_color = st.selectbox(
        "Secondary Color / Overtone",
        options=["None", "Violet", "Green", "Yellow", "Blue", "Red", "Pink", "Brown", "Gray"],
        index=0
    )
    weight_carats = st.number_input(
        "Weight in Carats (ct)",
        min_value=0.01, max_value=500.0, value=2.45,
        step=0.01, format="%.2f",
        help="Enter physical weight in carats."
    )
    st.markdown('<label style="font-weight:700;color:#EF4444;">Mohs Hardness (REQUIRED *)</label>', unsafe_allow_html=True)
    mohs_hardness = st.slider(
        "Mohs Scale (1.0 - 10.0)",
        min_value=1.0, max_value=10.0, value=9.0, step=0.1,
        help="Primary diagnostic scratch resistance rating on Mohs scale."
    )
    clarity = st.selectbox(
        "Clarity / Transparency",
        options=["Transparent (VVS/VS)", "Semi-Transparent (SI)", "Translucent", "Opaque"],
        index=0
    )
    refractive_index = st.number_input(
        "Refractive Index (RI)",
        min_value=1.30, max_value=2.50, value=1.76,
        step=0.005, format="%.3f",
        help="Optically measured Refractive Index (e.g. Sapphire 1.762-1.770)."
    )
    submit_button = st.form_submit_button(label="🔍 Identify & Evaluate Gemstone")

# ==========================================
# FORM SUBMISSION & VALIDATION
# ==========================================
if submit_button:
    if mohs_hardness is None or mohs_hardness < 1.0 or mohs_hardness > 10.0:
        st.toast("⚠️ Invalid Mohs Hardness rating! Must be between 1.0 and 10.0.", icon="⚠️")
        st.error("Please enter a valid Mohs Hardness rating on the sidebar before proceeding.")
    elif weight_carats is None or weight_carats <= 0:
        st.toast("⚠️ Carat weight must be greater than 0!", icon="⚠️")
        st.error("Please enter a valid carat weight greater than 0.")
    else:
        with st.status("🚀 Running GemAgent AI Multi-Agent Engine...", expanded=True) as status:
            st.write("🔬 **Agent 1 (Physical Identifier)**: Analyzing crystal structure, Mohs hardness, and optical traits...")
            time.sleep(0.5)
            try:
                payload = agent1.identify_gemstone(
                    shape=shape,
                    primary_color=primary_color,
                    secondary_color=secondary_color,
                    weight_carats=weight_carats,
                    mohs_hardness=mohs_hardness,
                    clarity=clarity,
                    refractive_index=refractive_index
                )
                st.session_state.agent1_output = payload
                st.write(f"✅ **Agent 1 Complete**: Identified **{payload.gemstone_name}** (Confidence: {payload.confidence_score}% {payload.confidence_level}).")

                st.write("💰 **Agent 2 (Market Evaluator & Reflection Analyzer)**: Querying ChromaDB RAG vector corpus & calculating market rates...")
                time.sleep(0.5)

                val_res = agent2.evaluate_market_and_reflection(payload)
                st.session_state.agent2_output = val_res
                st.write("✅ **Agent 2 Complete**: Valuation and Reflection Pattern analysis generated.")

                status.update(label="✨ GemAgent AI Analysis Successfully Completed!", state="complete", expanded=False)
                st.toast(f"✅ Successfully identified {payload.gemstone_name}!", icon="💎")
            except Exception as e:
                status.update(label="❌ Agent Workflow Error", state="error", expanded=True)
                st.error(f"Error during agent execution: {e}")

# ==========================================
# MAIN DASHBOARD
# ==========================================
if st.session_state.agent1_output is None:
    # Welcome / empty state
    st.markdown("""
<div style="text-align:center;padding:3rem 1rem;">
    <div style="font-size:4rem;margin-bottom:1rem;">💎 🔍 💰</div>
    <h2 style="color:#10B981;font-weight:700;">Welcome to GemAgent AI</h2>
    <p style="color:#9CA3AF;max-width:650px;margin:0 auto 2rem auto;font-size:1.1rem;">
        Use the sidebar parameters on the left to input physical gemstone measurements.
        GemAgent AI will execute dual-agent physical identification, Mohs hardness reflection analysis, and market pricing evaluation.
    </p>
</div>
""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
<div class="agent-card">
    <h4>🔬 Agent 1: Physical Identifier</h4>
    <p style="color:#9CA3AF;font-size:0.9rem;">
        Evaluates Mohs scratch resistance, refractive index, crystal group, and pleochroism traits to produce a verified IdentificationPayload.
    </p>
</div>
""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
<div class="agent-card">
    <h4>💰 Agent 2: Market &amp; Reflection</h4>
    <p style="color:#9CA3AF;font-size:0.9rem;">
        Queries ChromaDB vector RAG (NGJA rules &amp; Ceylon market data), calculates USD/LKR rates, and rules out look-alike stones.
    </p>
</div>
""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
<div class="agent-card">
    <h4>📚 Vector RAG &amp; Report Export</h4>
    <p style="color:#9CA3AF;font-size:0.9rem;">
        Retrieves trade regulations and exports complete diagnostic and valuation reports in downloadable Markdown format.
    </p>
</div>
""", unsafe_allow_html=True)

else:
    payload: IdentificationPayload = st.session_state.agent1_output
    agent2_res: Agent2Response = st.session_state.agent2_output

    col1, col2 = st.columns(2, gap="large")

    # ── COLUMN 1: AGENT 1 ────────────────────────────────
    with col1:
        badge_class = (
            "badge-pill-high" if payload.confidence_level == "High"
            else "badge-pill-medium" if payload.confidence_level == "Medium"
            else "badge-pill-low"
        )
        traits_html = "".join(
            f"<li style='margin-bottom:0.3rem;'>{t}</li>" for t in payload.key_optical_traits
        )
        st.markdown(f"""
<div class="agent-card">
    <div class="agent-header-1">
        <span style="font-weight:700;font-size:1.1rem;color:#10B981;">🔬 AGENT 1: PHYSICAL IDENTIFICATION</span>
        <span class="{badge_class}">{payload.confidence_score}% {payload.confidence_level} Confidence</span>
    </div>
    <h2 style="color:#F9FAFB;margin-top:0;font-weight:800;font-size:1.8rem;">💎 {payload.gemstone_name}</h2>
    <p style="color:#10B981;font-weight:600;margin-bottom:1.2rem;">Mineral Family: {payload.gem_family} Group</p>
    <div class="metric-grid">
        <div class="metric-tile">
            <div class="metric-label">Carat Weight</div>
            <div class="metric-value">{payload.weight_carats:.2f} ct</div>
        </div>
        <div class="metric-tile">
            <div class="metric-label">Mohs Hardness</div>
            <div class="metric-value" style="color:#10B981;">{payload.mohs_hardness:.1f}</div>
        </div>
        <div class="metric-tile">
            <div class="metric-label">Primary Color</div>
            <div class="metric-value" style="font-size:1.1rem;">{payload.primary_color}</div>
        </div>
    </div>
    <div style="background:rgba(14,17,23,0.5);border-radius:10px;padding:1rem;margin-bottom:1rem;">
        <h4 style="color:#10B981;margin-top:0;">📝 Physical Analysis &amp; Findings</h4>
        <p style="color:#D1D5DB;font-size:0.95rem;line-height:1.5;">{payload.diagnostic_notes}</p>
        <p style="color:#9CA3AF;font-size:0.88rem;margin-bottom:0;">
            <strong>Hardness Diagnostic:</strong> {payload.mohs_classification_note}
        </p>
    </div>
    <div style="background:rgba(14,17,23,0.5);border-radius:10px;padding:1rem;">
        <h4 style="color:#6EE7B7;margin-top:0;">🔍 Optical &amp; Physical Diagnostics</h4>
        <ul style="color:#D1D5DB;font-size:0.9rem;padding-left:1.2rem;margin-bottom:0;">
            {traits_html}
            <li>Refractive Index: {payload.refractive_index:.3f}</li>
            <li>Shape / Cut: {payload.shape}</li>
            <li>Clarity Grade: {payload.clarity}</li>
        </ul>
    </div>
</div>
""", unsafe_allow_html=True)

    # ── COLUMN 2: AGENT 2 ────────────────────────────────
    with col2:
        def _strip_html(text: str) -> str:
            cleaned = re.sub(r"<[^>]+>", "", text or "")
            return re.sub(r"\s+", " ", cleaned).strip()

        safe_valuation_summary = _strip_html(agent2_res.valuation_summary)
        safe_reflection_alert = _strip_html(agent2_res.reflection_alert_box)

        st.markdown('<div class="agent-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="agent-header-2">'
            '<span style="font-weight:700;font-size:1.1rem;color:#3B82F6;">💰 AGENT 2: MARKET VALUATION &amp; REFLECTION</span>'
            '<span style="background:rgba(59,130,246,0.2);color:#60A5FA;border:1px solid #3B82F6; '
            'padding:0.2rem 0.6rem;border-radius:9999px;font-weight:700;font-size:0.8rem;">'
            'RAG Vector Verified</span>'
            '</div>', unsafe_allow_html=True
        )

        st.markdown("#### Estimated Market Value")
        st.metric(label="Total Estimated Value (USD)", value=f"${agent2_res.total_estimated_value_usd:,.2f}")
        st.markdown(f"**Price per Carat:** ${agent2_res.estimated_price_per_carat_usd:,.2f} / ct")
        st.markdown(f"**Sri Lankan Market:** Rs. {agent2_res.total_estimated_value_lkr:,.2f} LKR  _(1 USD = {agent2_res.lkr_exchange_rate:.0f} LKR)_")
        st.markdown(f"{safe_valuation_summary}")

        st.markdown("#### 🔍 Mohs Hardness Reflection Alert")
        st.info(safe_reflection_alert)

        st.markdown("#### ⚖️ Candidate Look-Alike Reflection Analysis")
        for la in agent2_res.look_alike_reflections:
            st.markdown(
                f"**{la.gem_name} (Mohs {la.mohs_hardness:.1f})** — {la.reflection_status}  \n"
                f"{la.reasoning}"
            )
            st.markdown("---")

        st.markdown('</div>', unsafe_allow_html=True)

        # RAG Sources Expander
        with st.expander("📚 View RAG Vector Database Sources & Trade References"):
            if agent2_res.rag_sources:
                for idx, src in enumerate(agent2_res.rag_sources):
                    st.markdown(f"**Source {idx+1}:** `{src.get('source', 'NGJA Corpus')}`")
                    st.code(src.get("content", ""), language="text")
            else:
                st.info("NGJA Trade Guidelines & Market Reference Corpus applied.")

    # ==========================================
    # DOWNLOAD REPORT
    # ==========================================
    st.markdown("---")
    st.markdown("### 📄 Export Full Valuation & Identification Report")

    report_md = f"""# GEMAGENT AI — OFFICIAL GEMSTONE EVALUATION REPORT
Generated Date: 2026-08-03
Reference ID: GEM-{int(time.time())}

## 1. AGENT 1: PHYSICAL IDENTIFICATION
- **Identified Gemstone:** {payload.gemstone_name}
- **Mineral Family:** {payload.gem_family}
- **Carat Weight:** {payload.weight_carats:.2f} ct
- **Mohs Hardness:** {payload.mohs_hardness:.1f}
- **Primary Color:** {payload.primary_color}
- **Secondary Color:** {payload.secondary_color}
- **Shape / Cut:** {payload.shape}
- **Clarity:** {payload.clarity}
- **Refractive Index:** {payload.refractive_index:.3f}
- **Confidence Rating:** {payload.confidence_score:.1f}% ({payload.confidence_level})
- **Diagnostic Notes:** {payload.diagnostic_notes}
- **Mohs Assessment:** {payload.mohs_classification_note}

## 2. AGENT 2: MARKET VALUATION & REFLECTION
- **Estimated Price per Carat:** ${agent2_res.estimated_price_per_carat_usd:,.2f} USD
- **Total Estimated Value (USD):** ${agent2_res.total_estimated_value_usd:,.2f} USD
- **Total Estimated Value (LKR):** Rs. {agent2_res.total_estimated_value_lkr:,.2f} LKR (1 USD = {agent2_res.lkr_exchange_rate:.0f} LKR)
- **Valuation Summary:** {safe_valuation_summary}

### Look-Alike Reflection Analysis
{safe_reflection_alert}

"""
    for item in agent2_res.look_alike_reflections:
        report_md += f"- **{item.gem_name} (Mohs {item.mohs_hardness:.1f}):** [{item.reflection_status}] — {item.reasoning}\n"

    st.download_button(
        label="📥 Download Full Valuation Report (.md)",
        data=report_md,
        file_name=f"GemAgent_Report_{payload.gemstone_name.replace(' ', '_')}.md",
        mime="text/markdown"
    )
