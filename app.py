
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ── PAGE CONFIG ────────────────────────────────────────
st.set_page_config(
    page_title="SentiPulse · Social Intelligence Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── Root theme ── */
:root {
    --bg-primary:    #0a0e1a;
    --bg-card:       #111827;
    --bg-card2:      #1a2235;
    --accent-cyan:   #00d4ff;
    --accent-purple: #a855f7;
    --accent-green:  #22c55e;
    --accent-orange: #f97316;
    --accent-pink:   #ec4899;
    --text-primary:  #f1f5f9;
    --text-muted:    #94a3b8;
    --border:        rgba(255,255,255,0.07);
}

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif !important;
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0d1424 !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stCheckbox label,
[data-testid="stSidebar"] .stMultiSelect label {
    color: var(--text-muted) !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
}

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 16px 20px !important;
}
[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.6rem !important;
    font-weight: 600 !important;
    color: var(--accent-cyan) !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
    font-size: 11px !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
}
[data-testid="stMetricDelta"] { font-size: 12px !important; }

/* ── Section headers ── */
h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: -0.02em !important;
}

/* ── Info/success boxes ── */
.stAlert {
    background: rgba(0, 212, 255, 0.06) !important;
    border: 1px solid rgba(0, 212, 255, 0.25) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border-radius: 10px !important;
    overflow: hidden !important;
}

/* ── Tabs ── */
[data-testid="stTab"] {
    font-size: 13px !important;
    font-weight: 600 !important;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Plotly chart bg ── */
.js-plotly-plot { border-radius: 12px !important; overflow: hidden !important; }

/* ── Section badge ── */
.section-badge {
    display: inline-block;
    background: rgba(168,85,247,0.18);
    border: 1px solid rgba(168,85,247,0.4);
    color: #c084fc;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 20px;
    margin-left: 10px;
    vertical-align: middle;
}
.insight-box {
    background: rgba(0,212,255,0.05);
    border-left: 3px solid var(--accent-cyan);
    border-radius: 0 8px 8px 0;
    padding: 10px 16px;
    margin: 8px 0;
    font-size: 13px;
    color: #cbd5e1;
}
</style>
""", unsafe_allow_html=True)

# ── PLOTLY THEME ───────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(17,24,39,0)',
    plot_bgcolor='rgba(17,24,39,0)',
    font=dict(family='Space Grotesk', color='#94a3b8', size=12),
    title_font=dict(family='Space Grotesk', color='#f1f5f9', size=15, weight=600),
    xaxis=dict(gridcolor='rgba(255,255,255,0.05)', zerolinecolor='rgba(255,255,255,0.08)', color='#64748b'),
    yaxis=dict(gridcolor='rgba(255,255,255,0.05)', zerolinecolor='rgba(255,255,255,0.08)', color='#64748b'),
    legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#94a3b8', size=11)),
    margin=dict(t=50, b=30, l=40, r=20),
    colorway=['#00d4ff','#a855f7','#22c55e','#f97316','#ec4899','#facc15','#38bdf8','#fb7185'],
    hoverlabel=dict(bgcolor='#1e293b', font_color='#f1f5f9', bordercolor='rgba(255,255,255,0.1)'),
)
SENT_COLORS = {'Positive': '#22c55e', 'Neutral': '#38bdf8', 'Negative': '#fb7185'}
EMOS = {'Joy':'#facc15','Anger':'#ef4444','Sadness':'#60a5fa','Fear':'#c084fc',
        'Surprise':'#fb923c','Disgust':'#34d399','Trust':'#818cf8','Anticipation':'#f472b6',
        'Sad':'#60a5fa','Happy':'#facc15','Excited':'#fb923c','Bored':'#6b7280',
        'Anxious':'#c084fc','Confused':'#34d399','Neutral':'#94a3b8','Angry':'#ef4444'}

# ── LOAD DATA ──────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("dataset.csv")
    df['posted_datetime'] = pd.to_datetime(df['posted_datetime'])
    df['month_dt'] = df['posted_datetime'].dt.to_period('M').dt.to_timestamp()
    df['month']    = df['posted_datetime'].dt.to_period('M').astype(str)
    df['hour']     = df['posted_datetime'].dt.hour
    df['total_engagement'] = df['like_count'] + df['comment_count'] + df['share_count']
    lang_map = {'en':'English','es':'Spanish','fr':'French','de':'German','pt':'Portuguese',
                'ja':'Japanese','ko':'Korean','zh':'Chinese','ar':'Arabic','hi':'Hindi',
                'ur':'Urdu','ru':'Russian','it':'Italian','tr':'Turkish','nl':'Dutch'}
    df['language_name'] = df['language'].map(lang_map).fillna(df['language'].str.upper())
    return df

df_full = load_data()

# ── SIDEBAR ────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:12px 0 20px 0'>
      <div style='font-size:22px;font-weight:700;color:#f1f5f9;letter-spacing:-0.03em;'>
        🧠 SentiPulse <span style='color:#00d4ff'>AI</span>
      </div>
      <div style='font-size:11px;color:#64748b;margin-top:2px;letter-spacing:0.05em;'>
        SOCIAL INTELLIGENCE DASHBOARD
      </div>
    </div>
    """, unsafe_allow_html=True)

    nav = st.radio("Navigation", ["Overview", "Trends", "Explore", "Advanced", "Insights"],
                   label_visibility="collapsed")

    st.markdown("---")
    st.markdown("<div style='font-size:11px;color:#64748b;font-weight:600;letter-spacing:0.1em;margin-bottom:10px;'>FILTERS</div>", unsafe_allow_html=True)

    platforms  = ["All"] + sorted(df_full['platform'].dropna().unique().tolist())
    topics     = ["All"] + sorted(df_full['topic_category'].dropna().unique().tolist())
    sentiments = ["All"] + sorted(df_full['sentiment_label'].dropna().unique().tolist())
    locations  = ["All"] + sorted(df_full['user_location'].dropna().unique().tolist())

    sel_platform  = st.selectbox("Platform",       platforms)
    sel_topic     = st.selectbox("Topic Category", topics)
    sel_sentiment = st.selectbox("Sentiment",      sentiments)
    sel_location  = st.selectbox("Location",       locations)

    score_min, score_max = float(df_full['sentiment_score'].min()), float(df_full['sentiment_score'].max())
    sel_score = st.slider("Sentiment Score", round(score_min,2), round(score_max,2),
                          (round(score_min,2), round(score_max,2)), step=0.05)

    fol_min, fol_max = int(df_full['user_followers_count'].min()), int(df_full['user_followers_count'].max())
    sel_followers = st.slider("Followers Range", fol_min, fol_max, (fol_min, fol_max), step=5000)

    date_min = df_full['posted_datetime'].min().date()
    date_max = df_full['posted_datetime'].max().date()
    sel_dates = st.date_input("Date Range", value=(date_min, date_max),
                              min_value=date_min, max_value=date_max)

    only_verified = st.checkbox("Verified Users Only")
    only_trending = st.checkbox("Trending Posts Only")
    exclude_spam  = st.checkbox("Exclude Spam", value=True)
    exclude_sarc  = st.checkbox("Exclude Sarcasm")

    st.markdown("---")
    st.markdown(f"<div style='font-size:11px;color:#475569;text-align:center;'>Dataset · {len(df_full):,} posts · 27 features</div>", unsafe_allow_html=True)

# ── APPLY FILTERS ──────────────────────────────────────
df = df_full.copy()
if sel_platform  != "All": df = df[df['platform']        == sel_platform]
if sel_topic     != "All": df = df[df['topic_category']  == sel_topic]
if sel_sentiment != "All": df = df[df['sentiment_label'] == sel_sentiment]
if sel_location  != "All": df = df[df['user_location']   == sel_location]
df = df[(df['sentiment_score']      >= sel_score[0])     & (df['sentiment_score']      <= sel_score[1])]
df = df[(df['user_followers_count'] >= sel_followers[0]) & (df['user_followers_count'] <= sel_followers[1])]
if len(sel_dates) == 2:
    df = df[(df['posted_datetime'].dt.date >= sel_dates[0]) & (df['posted_datetime'].dt.date <= sel_dates[1])]
if only_verified: df = df[df['user_verified'] == True]
if only_trending: df = df[df['is_trending_topic'] == True]
if exclude_spam:  df = df[df['spam_flag']  == False]
if exclude_sarc:  df = df[df['sarcasm_detected'] == False]

if df.empty:
    st.warning("No data matches the current filters. Please adjust the sidebar filters.")
    st.stop()


# ══════════════════════════════════════════════════════
# ── HELPER ────────────────────────────────────────────
def apply_layout(fig, height=380, **kwargs):
    cfg = {**PLOTLY_LAYOUT, 'height': height, **kwargs}
    fig.update_layout(**cfg)
    return fig

def insight(txt):
    st.markdown(f"<div class='insight-box'>💡 {txt}</div>", unsafe_allow_html=True)

def section_header(icon, title, badge=""):
    badge_html = f"<span class='section-badge'>{badge}</span>" if badge else ""
    st.markdown(f"<h2 style='margin:0 0 4px 0;font-size:1.5rem;color:#f1f5f9;'>{icon} {title}{badge_html}</h2>", unsafe_allow_html=True)
    st.markdown("<hr style='margin:8px 0 20px 0;'>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# SECTION 1 — OVERVIEW
# ══════════════════════════════════════════════════════
if nav == "Overview":

    st.markdown(f"""
    <div style='margin-bottom:24px'>
      <h1 style='margin:0;font-size:2rem;font-weight:700;color:#f1f5f9;letter-spacing:-0.03em;'>
        Overview Dashboard
      </h1>
      <p style='color:#64748b;margin:4px 0 0 0;font-size:13px;'>
        Social Media Sentiment & AI Trends 2026 ·
        <span style='color:#00d4ff;font-weight:600;'>{len(df):,}</span> posts filtered
        of <span style='color:#94a3b8;'>{len(df_full):,}</span> total
      </p>
    </div>
    """, unsafe_allow_html=True)

    # ── KPI Cards ──
    section_header( "Key Performance Indicators", "SECTION 1")

    total_posts    = len(df)
    avg_eng        = df['engagement_score'].mean()
    pct_positive   = (df['sentiment_label'] == 'Positive').mean() * 100
    pct_negative   = (df['sentiment_label'] == 'Negative').mean() * 100
    avg_toxicity   = df['toxicity_score'].mean()
    top_platform   = df['platform'].value_counts().idxmax()
    top_topic      = df['topic_category'].value_counts().idxmax()
    pct_verified   = df['user_verified'].mean() * 100
    avg_likes      = df['like_count'].mean()
    trending_cnt   = df['is_trending_topic'].sum()
    avg_shares     = df['share_count'].mean()
    spam_pct       = df_full['spam_flag'].mean() * 100

    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("Total Posts",          f"{total_posts:,}")
    c2.metric("Avg Engagement",       f"{avg_eng:.3f}")
    c3.metric("Positive %",           f"{pct_positive:.1f}%",  f"+{pct_positive - pct_negative:.1f}pp vs Neg")
    c4.metric("Avg Toxicity",         f"{avg_toxicity:.2f}")
    c5.metric("Trending Posts",       f"{trending_cnt:,}")
    c6.metric("Verified Users %",     f"{pct_verified:.0f}%")

    c7,c8,c9,c10,c11,c12 = st.columns(6)
    c7.metric("Avg Likes",            f"{avg_likes:,.0f}")
    c8.metric("Avg Shares",           f"{avg_shares:,.0f}")
    c9.metric("Top Platform",         top_platform)
    c10.metric("Top Topic",           top_topic)
    c11.metric("Negative %",         f"{pct_negative:.1f}%")
    c12.metric("Spam Rate",           f"{spam_pct:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Dataset Composition ──
    section_header("Dataset Composition", "SECTION 2")

    col1, col2, col3 = st.columns(3)
    with col1:
        fig = px.pie(df, names='sentiment_label', title='Sentiment Distribution',
                     color='sentiment_label', color_discrete_map=SENT_COLORS, hole=0.5)
        fig.update_traces(textfont_size=12, textfont_color='white')
        apply_layout(fig, height=300, margin=dict(t=50,b=10,l=10,r=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.pie(df, names='platform', title='Posts by Platform', hole=0.5,
                     color_discrete_sequence=['#00d4ff','#a855f7','#22c55e','#f97316','#ec4899','#facc15'])
        fig.update_traces(textfont_size=12, textfont_color='white')
        apply_layout(fig, height=300, margin=dict(t=50,b=10,l=10,r=10))
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        emo_counts = df['emotion_label'].value_counts().reset_index()
        emo_counts.columns = ['emotion','count']
        emo_counts['color'] = emo_counts['emotion'].map(EMOS).fillna('#94a3b8')
        fig = px.pie(emo_counts, names='emotion', values='count', title='Emotion Distribution',
                     hole=0.5, color='emotion', color_discrete_map=EMOS)
        fig.update_traces(textfont_size=11, textfont_color='white')
        apply_layout(fig, height=300, margin=dict(t=50,b=10,l=10,r=10))
        st.plotly_chart(fig, use_container_width=True)

    insight(f"Dominant platform is **{top_platform}** · Top topic: **{top_topic}** · Positive posts: {pct_positive:.1f}% · Average toxicity: {avg_toxicity:.3f}")

    # ── Summary Statistics ──
    section_header("Summary Statistics", "SECTION 3")
    num_cols = ['like_count','comment_count','share_count','engagement_score',
                'sentiment_score','toxicity_score','user_followers_count','post_length','total_engagement']
    st.dataframe(df[num_cols].describe().round(3), use_container_width=True)

    insight("Saves and Shares show high skew (large std vs mean). A small number of viral posts pull the average up — median is the better central measure.")


# ══════════════════════════════════════════════════════
# SECTION 2 — TRENDS
# ══════════════════════════════════════════════════════
elif nav == "Trends":

    st.markdown("""
    <h1 style='margin:0 0 4px 0;font-size:2rem;font-weight:700;color:#f1f5f9;letter-spacing:-0.03em;'>
        Trend & Comparative Analysis
    </h1>
    <p style='color:#64748b;margin:0 0 24px 0;font-size:13px;'>
        Time-series patterns · Platform comparisons · Segmented views
    </p>
    """, unsafe_allow_html=True)

    # Monthly post volume
    section_header("Monthly Post Volume Trend", "TIME-SERIES")
    monthly = df.groupby('month_dt').size().reset_index(name='post_count').sort_values('month_dt')
    fig = px.line(monthly, x='month_dt', y='post_count', markers=True,
                  title='Monthly Post Volume Over Time',
                  color_discrete_sequence=['#00d4ff'])
    fig.update_traces(line_width=2.5, marker_size=8,
                      marker=dict(color='#00d4ff', line=dict(color='#0a0e1a', width=2)))
    fig.add_hrect(y0=monthly['post_count'].mean(), y1=monthly['post_count'].mean(),
                  line_dash='dash', line_color='#a855f7', annotation_text='Avg',
                  annotation_position='right', line_width=1.5)
    apply_layout(fig, height=320, xaxis_title='Month', yaxis_title='Post Count')
    st.plotly_chart(fig, use_container_width=True)

    insight("Look for seasonal spikes — months with high volume often coincide with trending AI news cycles or platform events.")

    # Monthly avg sentiment
    monthly_s = df.groupby('month_dt')['sentiment_score'].mean().reset_index().sort_values('month_dt')
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=monthly_s['month_dt'], y=monthly_s['sentiment_score'],
        mode='lines+markers', fill='tozeroy', name='Avg Sentiment',
        line=dict(color='#22c55e', width=2.5),
        fillcolor='rgba(34,197,94,0.08)',
        marker=dict(size=8, color='#22c55e', line=dict(color='#0a0e1a', width=2))
    ))
    fig2.add_hline(y=0, line_dash='dash', line_color='#fb7185', annotation_text='Neutral Line',
                   annotation_font_color='#fb7185')
    apply_layout(fig2, height=300, title='Monthly Average Sentiment Score',
                 xaxis_title='Month', yaxis_title='Avg Sentiment Score')
    st.plotly_chart(fig2, use_container_width=True)

    # Platform & Topic comparisons
    col1, col2 = st.columns(2)
    with col1:
        section_header("Sentiment by Platform", "GROUPED")
        grp = df.groupby(['platform','sentiment_label']).size().reset_index(name='count')
        fig = px.bar(grp, x='platform', y='count', color='sentiment_label',
                     barmode='group', title='Sentiment Distribution by Platform',
                     color_discrete_map=SENT_COLORS)
        apply_layout(fig, height=380)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        section_header("Sentiment by Topic", "STACKED")
        grp2 = df.groupby(['topic_category','sentiment_label']).size().reset_index(name='count')
        fig = px.bar(grp2, x='topic_category', y='count', color='sentiment_label',
                     barmode='stack', title='Sentiment Distribution by Topic',
                     color_discrete_map=SENT_COLORS)
        apply_layout(fig, height=380, xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    # Day of Week & Heatmap
    col3, col4 = st.columns(2)
    with col3:
        section_header("Engagement by Day of Week", "PATTERNS")
        dow_order = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
        fig = px.box(df, x='day_of_week', y='engagement_score',
                     category_orders={'day_of_week': dow_order},
                     title='Engagement Score by Day of Week',
                     color='day_of_week',
                     color_discrete_sequence=['#00d4ff','#a855f7','#22c55e','#f97316','#ec4899','#facc15','#38bdf8'])
        apply_layout(fig, height=380, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        section_header("🌡️", "Emotion × Topic Heatmap", "HEATMAP")
        heat = df.groupby(['emotion_label','topic_category']).size().reset_index(name='count')
        heat_pivot = heat.pivot(index='emotion_label', columns='topic_category', values='count').fillna(0)
        fig = px.imshow(heat_pivot, text_auto=True, title='Emotion × Topic Heatmap',
                        color_continuous_scale=[[0,'#0a0e1a'],[0.5,'#6d28d9'],[1,'#00d4ff']],
                        aspect='auto')
        apply_layout(fig, height=380)
        st.plotly_chart(fig, use_container_width=True)

    # Toxicity & Likes
    col5, col6 = st.columns(2)
    with col5:
        section_header("Toxicity by Sentiment", "VIOLIN")
        fig = px.violin(df, x='sentiment_label', y='toxicity_score',
                        color='sentiment_label', box=True,
                        title='Toxicity Distribution by Sentiment',
                        color_discrete_map=SENT_COLORS)
        apply_layout(fig, height=360, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with col6:
        section_header("Avg Engagement by Topic", "BAR")
        avg_eng_t = df.groupby('topic_category')['engagement_score'].mean().reset_index().sort_values('engagement_score')
        fig = px.bar(avg_eng_t, x='engagement_score', y='topic_category', orientation='h',
                     title='Avg Engagement Score by Topic',
                     color='engagement_score', color_continuous_scale='Plasma')
        apply_layout(fig, height=360)
        st.plotly_chart(fig, use_container_width=True)

    insight("Negative posts consistently show higher toxicity. Finance and Technology dominate in post volume. Sentiment varies significantly by platform.")


# ══════════════════════════════════════════════════════
# SECTION 3 — EXPLORE
# ══════════════════════════════════════════════════════
elif nav == "Explore":

    st.markdown("""
    <h1 style='margin:0 0 4px 0;font-size:2rem;font-weight:700;color:#f1f5f9;letter-spacing:-0.03em;'>
        Interactive Exploration
    </h1>
    <p style='color:#64748b;margin:0 0 24px 0;font-size:13px;'>
        Drill-down · Scatter explorer · Cross-dimension comparisons
    </p>
    """, unsafe_allow_html=True)

    # Scatter Explorer
    section_header("Scatter Explorer", "INTERACTIVE")
    numeric_cols = ['engagement_score','sentiment_score','toxicity_score',
                    'like_count','comment_count','share_count','user_followers_count','post_length']
    cat_cols = ['platform','sentiment_label','emotion_label','topic_category','day_of_week','user_location']

    c1,c2,c3,c4 = st.columns(4)
    x_ax   = c1.selectbox("X Axis",   numeric_cols, index=0)
    y_ax   = c2.selectbox("Y Axis",   numeric_cols, index=1)
    col_by = c3.selectbox("Color By", cat_cols,     index=1)
    siz_by = c4.selectbox("Size By",  ["None"] + numeric_cols, index=0)

    fig = px.scatter(df.sample(min(800, len(df)), random_state=42),
                     x=x_ax, y=y_ax, color=col_by,
                     size=siz_by if siz_by != "None" else None,
                     size_max=16, opacity=0.7,
                     hover_data=['platform','topic_category','sentiment_label'],
                     title=f'{y_ax} vs {x_ax} — coloured by {col_by}',
                     color_discrete_map={**SENT_COLORS, **EMOS})
    apply_layout(fig, height=440)
    st.plotly_chart(fig, use_container_width=True)

    insight("Drag to zoom, click legend to filter. Scatter pattern reveals clusters of viral vs. low-engagement posts.")

    # Language breakdown
    col1, col2 = st.columns(2)
    with col1:
        section_header("Posts by Language", "COMPARATIVE")
        lang_cnt = df['language_name'].value_counts().reset_index()
        lang_cnt.columns = ['language','count']
        fig = px.bar(lang_cnt.head(12), x='count', y='language', orientation='h',
                     title='Top Languages by Post Count',
                     color='count', color_continuous_scale='Viridis')
        apply_layout(fig, height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        section_header("Top Locations", "COMPARATIVE")
        loc_cnt = df['user_location'].value_counts().head(12).reset_index()
        loc_cnt.columns = ['location','count']
        fig = px.bar(loc_cnt, x='count', y='location', orientation='h',
                     title='Top User Locations by Post Count',
                     color='count', color_continuous_scale='Cividis')
        apply_layout(fig, height=380)
        st.plotly_chart(fig, use_container_width=True)

    # Verified vs Unverified
    col3, col4 = st.columns(2)
    with col3:
        section_header("Verified vs Unverified", "COMPARISON")
        ver = df.groupby('user_verified')[['engagement_score','like_count','share_count','toxicity_score']].mean().reset_index()
        ver['user_verified'] = ver['user_verified'].map({True:'Verified', False:'Unverified'})
        fig = px.bar(ver.melt(id_vars='user_verified'), x='variable', y='value',
                     color='user_verified', barmode='group',
                     title='Avg Metrics: Verified vs Unverified',
                     color_discrete_sequence=['#22c55e','#fb7185'])
        apply_layout(fig, height=360)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        section_header("Sarcasm & Spam Impact", "CONTENT SIGNALS")
        sarc = df.groupby('sarcasm_detected')[['engagement_score','toxicity_score']].mean().reset_index()
        sarc['sarcasm_detected'] = sarc['sarcasm_detected'].map({True:'Sarcastic', False:'Non-Sarcastic'})
        fig = px.bar(sarc.melt(id_vars='sarcasm_detected'), x='variable', y='value',
                     color='sarcasm_detected', barmode='group',
                     title='Avg Metrics: Sarcastic vs Non-Sarcastic',
                     color_discrete_sequence=['#f97316','#38bdf8'])
        apply_layout(fig, height=360)
        st.plotly_chart(fig, use_container_width=True)

    # Post Length Analysis
    section_header("Post Length Impact", "CONTENT STRATEGY")
    col5, col6 = st.columns(2)
    with col5:
        df['length_bucket'] = pd.cut(df['post_length'],
                                     bins=[0,50,100,150,200,300,500,9999],
                                     labels=['0-50','50-100','100-150','150-200','200-300','300-500','500+'])
        lb = df.groupby('length_bucket', observed=True)['engagement_score'].mean().reset_index()
        fig = px.bar(lb, x='length_bucket', y='engagement_score',
                     title='Avg Engagement by Post Length Bucket',
                     color='engagement_score', color_continuous_scale='Turbo')
        apply_layout(fig, height=320)
        st.plotly_chart(fig, use_container_width=True)
    with col6:
        fig = px.histogram(df, x='post_length', nbins=40,
                           title='Post Length Distribution',
                           color_discrete_sequence=['#a855f7'])
        fig.update_traces(opacity=0.8)
        apply_layout(fig, height=320)
        st.plotly_chart(fig, use_container_width=True)

    insight("Nano-accounts (<10K followers) often achieve higher engagement rates than macro accounts. Sarcasm shows significantly elevated toxicity scores.")

    # Raw Data
    with st.expander(f"View Filtered Raw Data ({len(df):,} rows)"):
        cols = ['platform','posted_datetime','sentiment_label','emotion_label','topic_category',
                'like_count','engagement_score','toxicity_score','user_verified',
                'is_trending_topic','user_location','language_name','sarcasm_detected']
        st.dataframe(df[cols].head(100), use_container_width=True)


# ══════════════════════════════════════════════════════
# SECTION 4 — ADVANCED
# ══════════════════════════════════════════════════════
elif nav == "Advanced":

    st.markdown("""
    <h1 style='margin:0 0 4px 0;font-size:2rem;font-weight:700;color:#f1f5f9;letter-spacing:-0.03em;'>
        Advanced Analytics
    </h1>
    <p style='color:#64748b;margin:0 0 24px 0;font-size:13px;'>
        Clustering · Anomaly detection · Predictive modelling · Feature importance
    </p>
    """, unsafe_allow_html=True)

    # ── Clustering ──
    section_header("Post Clustering (KMeans + PCA)", "UNSUPERVISED ML")

    st.info("**What this shows:** We group posts into behavioural clusters using KMeans on 6 features. PCA reduces the high-dimensional space to 2D for visual interpretation. Each cluster represents a distinct posting archetype.")

    feat_cols = ['engagement_score','toxicity_score','like_count','sentiment_score','share_count','comment_count']
    df_feat = df[feat_cols].fillna(0)
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(df_feat)

    n_clusters = st.slider("Number of Clusters (K)", 2, 6, 4, step=1)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df = df.copy()
    df['cluster'] = km.fit_predict(X_scaled).astype(str)

    pca = PCA(n_components=2, random_state=42)
    pcs = pca.fit_transform(X_scaled)
    df['PC1'] = pcs[:,0]; df['PC2'] = pcs[:,1]
    var_exp = pca.explained_variance_ratio_.sum() * 100

    fig = px.scatter(df.sample(min(1000, len(df)), random_state=1),
                     x='PC1', y='PC2', color='cluster',
                     title=f'Post Clusters in PCA Space (K={n_clusters}) — explains {var_exp:.1f}% variance',
                     hover_data=['platform','sentiment_label','topic_category'],
                     opacity=0.65,
                     color_discrete_sequence=['#00d4ff','#a855f7','#22c55e','#f97316','#ec4899','#facc15'])
    apply_layout(fig, height=420)
    st.plotly_chart(fig, use_container_width=True)

    # Cluster profiles
    st.markdown("**Cluster Profiles (mean values)**")
    profile_cols = ['engagement_score','like_count','share_count','comment_count','toxicity_score','sentiment_score','user_followers_count']
    cluster_profile = df.groupby('cluster')[profile_cols].mean().round(3)
    st.dataframe(cluster_profile, use_container_width=True)
    insight("Clusters with high virality + low follower count are likely micro-accounts punching above their weight — prime candidates for partnerships.")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Anomaly Detection ──
    section_header("Anomaly Detection (Isolation Forest)", "OUTLIER ANALYSIS")
    st.info(" **What this shows:** Isolation Forest identifies statistically anomalous posts — those whose combination of metrics is highly unusual. Anomalies can be viral outliers, data errors, or uniquely effective posts worth studying.")

    contamination = st.slider(" Anomaly Sensitivity (contamination rate)", 0.01, 0.20, 0.05, step=0.01)

    iso = IsolationForest(contamination=contamination, random_state=42, n_estimators=100)
    df['anomaly']       = iso.fit_predict(df_feat)
    df['anomaly_score'] = iso.decision_function(df_feat)
    df['anomaly_label'] = df['anomaly'].map({1: 'Normal', -1: 'Anomaly'})
    n_anom = (df['anomaly'] == -1).sum()

    st.metric("Anomalies Detected", f"{n_anom:,} posts ({n_anom/len(df)*100:.1f}%)")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.scatter(df.sample(min(800, len(df)), random_state=42),
                         x='engagement_score', y='toxicity_score',
                         color='anomaly_label',
                         color_discrete_map={'Normal':'#334155','🚨 Anomaly':'#fb7185'},
                         size='like_count', size_max=16, opacity=0.7,
                         hover_data=['platform','sentiment_label','topic_category'],
                         title='Anomaly: Engagement vs Toxicity')
        apply_layout(fig, height=420)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.scatter(df.sample(min(800, len(df)), random_state=42),
                         x='sentiment_score', y='like_count',
                         color='anomaly_label',
                         color_discrete_map={'Normal':'#334155','Anomaly':'#fb7185'},
                         opacity=0.7,
                         hover_data=['platform','topic_category'],
                         title='Anomaly: Sentiment Score vs Likes')
        apply_layout(fig, height=420)
        st.plotly_chart(fig, use_container_width=True)

    fig3 = px.histogram(df, x='anomaly_score', color='anomaly_label', nbins=50,
                        barmode='overlay', opacity=0.75,
                        color_discrete_map={'Normal':'#38bdf8','Anomaly':'#fb7185'},
                        title='Anomaly Score Distribution')
    fig3.add_vline(x=0, line_dash='dash', line_color='#facc15',
                   annotation_text='Decision Boundary', annotation_font_color='#facc15')
    apply_layout(fig3, height=300)
    st.plotly_chart(fig3, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        ap = df[df['anomaly']==-1]['platform'].value_counts().reset_index()
        ap.columns = ['platform','count']
        fig = px.bar(ap, x='platform', y='count', title='Anomalies by Platform',
                     color='platform', color_discrete_sequence=['#00d4ff','#a855f7','#22c55e','#f97316','#ec4899'])
        apply_layout(fig, height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        at = df[df['anomaly']==-1]['topic_category'].value_counts().reset_index()
        at.columns = ['topic','count']
        fig = px.bar(at, x='topic', y='count', title='Anomalies by Topic',
                     color='count', color_continuous_scale='Reds')
        apply_layout(fig, height=300, xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    with st.expander(f"View Anomalous Posts Table ({n_anom:,} posts)"):
        anom_df = df[df['anomaly']==-1].sort_values('anomaly_score')[
            ['platform','topic_category','sentiment_label','emotion_label',
             'engagement_score','toxicity_score','like_count','anomaly_score','user_verified']].head(50)
        st.dataframe(anom_df, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Feature Importance ──
    section_header("Feature Importance for Engagement Score", "RANDOM FOREST")
    st.info("**What this shows:** A Random Forest regression trained on post features to predict engagement score. Feature importance reveals which factors most strongly drive how well a post performs.")

    rf_features = ['like_count','comment_count','share_count','toxicity_score','sentiment_score',
                   'user_followers_count','post_length','user_verified','is_trending_topic','sarcasm_detected']
    df_rf = df[rf_features + ['engagement_score']].dropna()
    for c in ['user_verified','is_trending_topic','sarcasm_detected']:
        df_rf[c] = df_rf[c].astype(int)

    rf = RandomForestRegressor(n_estimators=80, random_state=42, max_depth=8)
    rf.fit(df_rf[rf_features], df_rf['engagement_score'])
    fi = pd.DataFrame({'feature': rf_features, 'importance': rf.feature_importances_}).sort_values('importance')

    fig = px.bar(fi, x='importance', y='feature', orientation='h',
                 title=f"Feature Importances for Engagement Score Prediction (R² ≈ {rf.score(df_rf[rf_features], df_rf['engagement_score']):.3f})",
                 color='importance', color_continuous_scale='Plasma')
    apply_layout(fig, height=400)
    st.plotly_chart(fig, use_container_width=True)

    top_feat = fi.iloc[-1]['feature']
    insight(f"**{top_feat}** is the strongest predictor of engagement. Focus content strategy investments on factors in the top 3 for maximum ROI.")


# ══════════════════════════════════════════════════════
# SECTION 5 — INSIGHTS
# ══════════════════════════════════════════════════════
elif nav == "Insights":

    st.markdown("""
    <h1 style='margin:0 0 4px 0;font-size:2rem;font-weight:700;color:#f1f5f9;letter-spacing:-0.03em;'>
        Business Insights & Strategy
    </h1>
    <p style='color:#64748b;margin:0 0 24px 0;font-size:13px;'>
        Synthesised findings · Actionable recommendations · Content optimisation
    </p>
    """, unsafe_allow_html=True)

    # ── Optimal Posting Time ──
    section_header("Optimal Posting Time Guide", "ACTIONABLE")

    dow_order = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
    heat_data = df.groupby(['day_of_week','hour'])['engagement_score'].mean().reset_index()
    heat_pivot = heat_data.pivot(index='day_of_week', columns='hour', values='engagement_score')
    heat_pivot = heat_pivot.reindex([d for d in dow_order if d in heat_pivot.index])

    col1, col2 = st.columns([2,1])
    with col1:
        fig = px.imshow(heat_pivot, title='Avg Engagement Rate by Posting Time (Day × Hour)',
                        color_continuous_scale=[[0,'#0a0e1a'],[0.4,'#7c3aed'],[0.7,'#ec4899'],[1,'#fbbf24']],
                        aspect='auto', text_auto='.3f')
        fig.update_layout(xaxis_title='Hour of Day', yaxis_title='Day of Week')
        apply_layout(fig, height=320)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        best = heat_data.sort_values('engagement_score', ascending=False).head(10)
        best.columns = ['Day','Hour','Eng %']
        best['Eng %'] = best['Eng %'].round(4)
        st.markdown("** Top 10 Posting Windows**")
        st.dataframe(best.reset_index(drop=True), use_container_width=True, height=300)

    insight("Dark cells = high engagement windows. Scheduling posts 15-30 min before peak windows ensures they're indexed before traffic spikes.")

    # ── Platform × Topic Matrix ──
    section_header("Platform × Topic Performance Matrix", "PIVOT TABLE")
    pt = df.groupby(['platform','topic_category'])['engagement_score'].mean().unstack(fill_value=0)
    fig = px.imshow(pt, text_auto='.3f', title='Avg Engagement Rate: Platform × Topic Category',
                    color_continuous_scale=[[0,'#0a0e1a'],[0.5,'#4f46e5'],[1,'#00d4ff']],
                    aspect='auto')
    apply_layout(fig, height=350)
    st.plotly_chart(fig, use_container_width=True)
    insight("Green cells = high-performing combos. Use this matrix to identify untapped opportunities — e.g. a category with strong performance but low posted reels.")

    # ── Sentiment Score Trends by Topic ──
    section_header("Sentiment Trends by Topic", "TREND")
    monthly_topic = df.groupby(['month_dt','topic_category'])['sentiment_score'].mean().reset_index()
    top_topics = df['topic_category'].value_counts().head(5).index.tolist()
    mt_filtered = monthly_topic[monthly_topic['topic_category'].isin(top_topics)]
    fig = px.line(mt_filtered, x='month_dt', y='sentiment_score', color='topic_category',
                  title='Monthly Avg Sentiment Score — Top 5 Topics',
                  markers=True, color_discrete_sequence=['#00d4ff','#a855f7','#22c55e','#f97316','#ec4899'])
    fig.add_hline(y=0, line_dash='dash', line_color='#fb7185', annotation_text='Neutral')
    apply_layout(fig, height=350)
    st.plotly_chart(fig, use_container_width=True)

    # ── Follower Tier Analysis ──
    section_header("Follower Tier Analysis", "GROWTH ANALYSIS")
    bins   = [0, 10_000, 50_000, 100_000, 500_000, 10_000_000]
    labels = ['Nano (<10K)','Micro (10-50K)','Mid (50-100K)','Macro (100-500K)','Mega (500K+)']
    df['follower_tier'] = pd.cut(df['user_followers_count'], bins=bins, labels=labels)

    col3, col4 = st.columns(2)
    with col3:
        ft = df.groupby('follower_tier', observed=True)['engagement_score'].mean().reset_index()
        fig = px.bar(ft, x='follower_tier', y='engagement_score',
                     title='Avg Engagement Rate by Follower Tier',
                     color='engagement_score', color_continuous_scale='Viridis')
        apply_layout(fig, height=320)
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        ft2 = df.groupby('follower_tier', observed=True)['user_followers_count'].count().reset_index()
        ft2.columns = ['tier','count']
        fig = px.pie(ft2, names='tier', values='count', hole=0.5,
                     title='Post Distribution by Follower Tier',
                     color_discrete_sequence=['#00d4ff','#a855f7','#22c55e','#f97316','#ec4899'])
        apply_layout(fig, height=320)
        st.plotly_chart(fig, use_container_width=True)

    # ── Actionable Recommendations ──
    section_header("Actionable Recommendations", "STRATEGY")
    rec_cols = st.columns(3)
    recs = [
        ("Prioritise High-Engagement Platforms",
         f"**{df.groupby('platform')['engagement_score'].mean().idxmax()}** leads in avg engagement. Allocate 40-50% of content budget to your top-performing platform before diversifying."),
        ("Time Your Posts Strategically",
         "Post during peak engagement windows identified in the heatmap above. Even a 1-2 hour shift can significantly affect reach and first-hour velocity."),
        ("Always Use Verified Accounts",
         "Verified accounts consistently achieve higher saves and comments. Every post should have at least one clear action — like, share, or comment link in bio."),
        ("Hashtag Sweet Spot",
         "Aim for 3-15 generic hashtags. Too few = low discovery, too many = spam signals. Caption length shows diminishing returns beyond ~150 chars for most post types."),
        ("Monitor Anomalies Weekly",
         "Check the Anomaly Detection tab weekly. Viral outliers reveal what content conditions produce extraordinary results — replicating these is your key growth strategy."),
        ("Expand to Underserved Locations",
         "Some high-volume locations show below-average engagement, suggesting oversaturation. Explore emerging markets in your dataset for fresh audience growth."),
    ]
    for i, (title, body) in enumerate(recs):
        with rec_cols[i % 3]:
            st.markdown(f"""
            <div style='background:#111827;border:1px solid rgba(255,255,255,0.08);border-radius:12px;
                        padding:18px;margin-bottom:14px;min-height:130px;'>
              <div style='font-weight:600;font-size:13px;color:#f1f5f9;margin-bottom:8px;'>{title}</div>
              <div style='font-size:12px;color:#94a3b8;line-height:1.6;'>{body}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"<div style='font-size:11px;color:#475569;text-align:center;'> SentiPulse AI · Social Media Sentiment & AI Trends Dashboard · Dataset: {len(df_full):,} posts × 27 features · Built with Streamlit + Plotly + Scikit-learn</div>",
                unsafe_allow_html=True)

