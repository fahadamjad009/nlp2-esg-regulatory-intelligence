"""
NLP2 — ESG & Regulatory Document Intelligence
Full interactive dashboard — NER, topics, summarisation, word cloud,
similarity heatmap, co-occurrence network, ESG gauge, treemap, scatter.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
import sys, os, tempfile
from io import BytesIO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from pdf_extractor import extract_text_from_pdf, extract_sentences
from ner_pipeline import load_spacy_model, run_ner_pipeline, entity_summary
from topic_modeller import assign_topics, get_topic_summary, ESG_TOPICS
from summariser import extractive_summary, topic_summaries

st.set_page_config(
    page_title="ESG Document Intelligence",
    page_icon="🌿",
    layout="wide",
)

st.markdown("""
<style>
    .main { background-color: #0A0F1E; }
    .block-container { padding-top: 1.5rem; padding-left: 2rem; padding-right: 2rem; }
    .stButton > button {
        background: linear-gradient(90deg, #065F46, #10B981);
        color: white; border: none; border-radius: 10px;
        padding: 0.5rem 2rem; font-size: 1rem; font-weight: 600;
    }
    .stButton > button:hover { background: linear-gradient(90deg, #047857, #34D399); }
    .result-box {
        background: linear-gradient(135deg, #0F172A, #064E3B);
        border: 1px solid #10B981; border-radius: 16px;
        padding: 1.2rem 1.5rem; margin: 0.5rem 0;
    }
    .footer { color: #475569; font-size: 0.78rem; text-align: center; margin-top: 2rem; }
    h1 { background: linear-gradient(90deg, #10B981, #34D399);
         -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    [data-testid="stMetricValue"] { color: #F1F5F9 !important; }
</style>
""", unsafe_allow_html=True)

PLOT_BG  = "#0A0F1E"
PAPER_BG = "#111827"
GRID_COL = "#1E3A5F"
TEXT_COL = "#94A3B8"
GREEN    = "#10B981"
BLUE     = "#3B82F6"
PURPLE   = "#8B5CF6"
YELLOW   = "#FBBF24"
RED      = "#F87171"
ORANGE   = "#F97316"

TOPIC_COLORS = {
    "Climate & Emissions":    "#10B981",
    "Water & Biodiversity":   "#3B82F6",
    "Diversity & Social":     "#8B5CF6",
    "Governance & Risk":      "#FBBF24",
    "Regulatory & Reporting": "#F87171",
    "Financial & Investment": "#F97316",
}

ESG_WEIGHTS = {
    "environmental": 0.4,
    "governance":    0.35,
    "social":        0.25,
}

STOP_WORDS = {
    "the","and","of","to","in","a","is","our","we","are","for","by","that",
    "with","as","at","be","was","has","have","an","on","this","from","it",
    "its","been","all","not","will","per","or","their","which","they","also",
    "across","into","us","new","year","fiscal","total","percent","number",
}

def dark_layout(fig, title="", height=350):
    fig.update_layout(
        title=dict(text=title, font=dict(color="#F1F5F9", size=14)),
        plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
        font=dict(color=TEXT_COL), height=height,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig

@st.cache_resource
def get_nlp():
    return load_spacy_model()

@st.cache_resource
def get_sentence_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🌿 ESG & Regulatory Document Intelligence")
st.markdown(
    "Upload any ESG report or regulatory filing — instantly get **NER extraction**, "
    "**topic modelling**, **semantic similarity**, **ESG scoring**, "
    "**word cloud**, **co-occurrence network**, and **extractive summarisation**. "
    "Powered by spaCy · Sentence Transformers · Plotly"
)
st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📄 Document Input")
    uploaded_file = st.file_uploader("Upload ESG/Regulatory PDF", type=["pdf"])
    use_sample = st.button("Use Sample ESG Report", type="primary")
    st.markdown("---")
    st.markdown("**Visualisation Settings**")
    n_summary = st.slider("Summary sentences", 3, 10, 6)
    top_n_entities = st.slider("Top entities per type", 5, 15, 8)
    min_word_freq = st.slider("Min word frequency (word cloud)", 1, 5, 1)
    st.markdown("---")
    st.caption("Sample: Synthetic BHP ESG Report 2023")

# ── Session state ─────────────────────────────────────────────────────────────
for key in ["processed","df","ent_df","topic_summary","topic_sums","summary_df","embeddings"]:
    if key not in st.session_state:
        st.session_state[key] = None
if "processed" not in st.session_state:
    st.session_state.processed = False

# ── Processing pipeline ───────────────────────────────────────────────────────
def process_document(pdf_path):
    from sklearn.metrics.pairwise import cosine_similarity

    with st.spinner("📄 Extracting text..."):
        pages = extract_text_from_pdf(pdf_path)
        sentences = extract_sentences(pages)
        df = pd.DataFrame(sentences)

    with st.spinner("🔍 Running NER..."):
        nlp = get_nlp()
        df, ent_df = run_ner_pipeline(df, nlp)

    with st.spinner("📊 Topic modelling..."):
        model = get_sentence_model()
        topic_names = list(ESG_TOPICS.keys())
        topic_descs = [v[0] for v in ESG_TOPICS.values()]
        topic_embs  = model.encode(topic_descs)
        sent_embs   = model.encode(df["sentence"].tolist())
        sims = cosine_similarity(sent_embs, topic_embs)
        df["topic"]       = [topic_names[np.argmax(r)] for r in sims]
        df["topic_score"] = [round(float(r.max()), 4) for r in sims]

    with st.spinner("📝 Summarising..."):
        summary_df, _ = extractive_summary(df, n_sentences=n_summary)
        topic_sums     = topic_summaries(df)

    topic_sum_df = get_topic_summary(df)
    return df, ent_df, topic_sum_df, topic_sums, summary_df, sent_embs

# ── Trigger ───────────────────────────────────────────────────────────────────
if use_sample and os.path.exists("data/sentences_with_topics.csv"):
    from sklearn.metrics.pairwise import cosine_similarity
    df      = pd.read_csv("data/sentences_with_topics.csv")
    ent_df  = pd.read_csv("data/entities.csv") if os.path.exists("data/entities.csv") else pd.DataFrame()
    topic_sum_df = get_topic_summary(df)
    summary_df, _ = extractive_summary(df, n_sentences=n_summary)
    topic_sums    = topic_summaries(df)
    model = get_sentence_model()
    sent_embs = model.encode(df["sentence"].tolist())
    st.session_state.update({
        "processed": True, "df": df, "ent_df": ent_df,
        "topic_summary": topic_sum_df, "topic_sums": topic_sums,
        "summary_df": summary_df, "embeddings": sent_embs,
    })
    st.success("✅ Sample ESG report loaded.")

elif uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name
    df, ent_df, topic_sum_df, topic_sums, summary_df, sent_embs = process_document(tmp_path)
    st.session_state.update({
        "processed": True, "df": df, "ent_df": ent_df,
        "topic_summary": topic_sum_df, "topic_sums": topic_sums,
        "summary_df": summary_df, "embeddings": sent_embs,
    })
    st.success(f"✅ Processed {len(df)} sentences.")

# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.processed:
    df         = st.session_state.df
    ent_df     = st.session_state.ent_df
    topic_sum  = st.session_state.topic_summary
    topic_sums = st.session_state.topic_sums
    summary_df = st.session_state.summary_df
    embeddings = st.session_state.embeddings

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Overview & ESG Score",
        "☁️ Word Cloud",
        "🔍 Named Entities",
        "🗂️ Topics & Treemap",
        "🧠 Semantic Similarity",
        "📝 Summary",
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — OVERVIEW + ESG GAUGE
    # ══════════════════════════════════════════════════════════════════════════
    with tab1:
        st.subheader("Document Overview")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Sentences", len(df))
        c2.metric("Entities", len(ent_df) if not ent_df.empty else 0)
        c3.metric("Topics", len(topic_sum))
        c4.metric("Pages", int(df["page"].max()) if "page" in df.columns else "—")
        esg_counts = df["esg_category"].value_counts()
        env_pct = int(esg_counts.get("environmental", 0) / len(df) * 100)
        c5.metric("Environmental %", f"{env_pct}%")

        st.markdown("---")
        col_gauge, col_pie = st.columns(2)

        with col_gauge:
            # ESG Composite Score Gauge
            total = len(df)
            env_score = esg_counts.get("environmental", 0) / total * 100
            gov_score = esg_counts.get("governance", 0)    / total * 100
            soc_score = esg_counts.get("social", 0)        / total * 100
            esg_score = (
                env_score * ESG_WEIGHTS["environmental"] +
                gov_score * ESG_WEIGHTS["governance"] +
                soc_score * ESG_WEIGHTS["social"]
            )
            esg_score = min(round(esg_score * 2.5, 1), 100)

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=esg_score,
                delta={"reference": 50, "valueformat": ".1f"},
                title={"text": "ESG Composite Score", "font": {"color": "#F1F5F9", "size": 16}},
                number={"font": {"color": "#10B981", "size": 48}, "suffix": "/100"},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": TEXT_COL},
                    "bar":  {"color": GREEN},
                    "bgcolor": PAPER_BG,
                    "steps": [
                        {"range": [0,  40], "color": "#7F1D1D"},
                        {"range": [40, 70], "color": "#78350F"},
                        {"range": [70, 100],"color": "#064E3B"},
                    ],
                    "threshold": {
                        "line": {"color": "#34D399", "width": 4},
                        "thickness": 0.75,
                        "value": esg_score,
                    },
                },
            ))
            fig_gauge.update_layout(
                paper_bgcolor=PAPER_BG, font={"color": TEXT_COL},
                height=320, margin=dict(l=30, r=30, t=60, b=20),
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Sub-scores
            sc1, sc2, sc3 = st.columns(3)
            sc1.metric("🌍 Environmental", f"{env_score:.1f}%")
            sc2.metric("⚖️ Governance",    f"{gov_score:.1f}%")
            sc3.metric("👥 Social",         f"{soc_score:.1f}%")

        with col_pie:
            fig_pie = go.Figure(go.Pie(
                labels=[l.upper() for l in esg_counts.index],
                values=esg_counts.values,
                hole=0.55,
                marker_colors=[GREEN, BLUE, PURPLE, TEXT_COL],
            ))
            fig_pie = dark_layout(fig_pie, "ESG Category Distribution", 320)
            st.plotly_chart(fig_pie, use_container_width=True)

        # Sentence importance scatter
        st.markdown("---")
        st.subheader("📍 Sentence Importance vs Topic Confidence")
        if "importance_score" not in df.columns:
            from summariser import score_sentence
            df["importance_score"] = [
                score_sentence(s, i, len(df))
                for i, s in enumerate(df["sentence"].tolist())
            ]

        fig_scatter = go.Figure()
        for topic in df["topic"].unique():
            tdf = df[df["topic"] == topic]
            fig_scatter.add_trace(go.Scatter(
                x=tdf["topic_score"],
                y=tdf["importance_score"],
                mode="markers",
                name=topic,
                marker=dict(
                    color=TOPIC_COLORS.get(topic, GREEN),
                    size=10, opacity=0.8,
                    line=dict(color="#0A0F1E", width=1),
                ),
                hovertemplate="<b>%{text}</b><br>Confidence: %{x:.2f}<br>Importance: %{y:.1f}",
                text=[s[:80] + "..." for s in tdf["sentence"]],
            ))
        fig_scatter = dark_layout(fig_scatter, "Sentence Importance vs Topic Confidence", 400)
        fig_scatter.update_xaxes(title="Topic Confidence", gridcolor=GRID_COL)
        fig_scatter.update_yaxes(title="Importance Score", gridcolor=GRID_COL)
        fig_scatter.update_layout(legend=dict(bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_scatter, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — WORD CLOUD
    # ══════════════════════════════════════════════════════════════════════════
    with tab2:
        st.subheader("☁️ ESG Term Word Cloud")

        wc_topic = st.selectbox(
            "Filter by topic:",
            ["All Topics"] + list(df["topic"].unique()),
        )
        wc_category = st.selectbox(
            "Filter by ESG category:",
            ["All Categories"] + list(df["esg_category"].unique()),
        )

        wc_df = df.copy()
        if wc_topic != "All Topics":
            wc_df = wc_df[wc_df["topic"] == wc_topic]
        if wc_category != "All Categories":
            wc_df = wc_df[wc_df["esg_category"] == wc_category]

        all_text = " ".join(wc_df["sentence"].tolist()).lower()
        words = [
            w.strip(".,;:()'\"")
            for w in all_text.split()
            if len(w) > 3 and w not in STOP_WORDS
        ]
        word_freq = Counter(words)
        word_freq = {k: v for k, v in word_freq.items() if v >= min_word_freq}

        if word_freq:
            wc = WordCloud(
                width=1200, height=500,
                background_color="#0A0F1E",
                colormap="Greens",
                max_words=80,
                prefer_horizontal=0.8,
            ).generate_from_frequencies(word_freq)

            fig_wc, ax = plt.subplots(figsize=(14, 5))
            fig_wc.patch.set_facecolor("#0A0F1E")
            ax.set_facecolor("#0A0F1E")
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig_wc)

            # Top 20 words bar
            top_words = pd.DataFrame(
                word_freq.items(), columns=["word", "count"]
            ).nlargest(20, "count")
            fig_words = go.Figure(go.Bar(
                x=top_words["count"],
                y=top_words["word"],
                orientation="h",
                marker_color=GREEN,
                text=top_words["count"],
                textposition="outside",
            ))
            fig_words = dark_layout(fig_words, "Top 20 ESG Terms", 500)
            fig_words.update_xaxes(gridcolor=GRID_COL)
            fig_words.update_yaxes(showgrid=False, autorange="reversed")
            st.plotly_chart(fig_words, use_container_width=True)
        else:
            st.info("No words meet the frequency threshold — lower the slider.")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3 — NAMED ENTITIES + CO-OCCURRENCE NETWORK
    # ══════════════════════════════════════════════════════════════════════════
    with tab3:
        st.subheader("🔍 Named Entity Recognition")

        if ent_df.empty:
            st.info("No entities extracted.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Entities", len(ent_df))
            c2.metric("Entity Types",   ent_df["label"].nunique())
            c3.metric("Unique Entities",ent_df["text"].nunique())

            entity_type_filter = st.multiselect(
                "Filter entity types:",
                options=ent_df["label"].unique().tolist(),
                default=ent_df["label"].unique().tolist(),
            )
            filtered_ents = ent_df[ent_df["label"].isin(entity_type_filter)]

            col_a, col_b = st.columns(2)
            with col_a:
                label_counts = filtered_ents["label"].value_counts()
                fig_ent_bar = go.Figure(go.Bar(
                    x=label_counts.index,
                    y=label_counts.values,
                    marker_color=[GREEN, BLUE, PURPLE, YELLOW, RED, ORANGE],
                    text=label_counts.values,
                    textposition="outside",
                ))
                fig_ent_bar = dark_layout(fig_ent_bar, "Entity Type Distribution", 300)
                fig_ent_bar.update_xaxes(showgrid=False)
                fig_ent_bar.update_yaxes(gridcolor=GRID_COL)
                st.plotly_chart(fig_ent_bar, use_container_width=True)

            with col_b:
                fig_ent_pie = go.Figure(go.Pie(
                    labels=label_counts.index,
                    values=label_counts.values,
                    hole=0.4,
                    marker_colors=[GREEN, BLUE, PURPLE, YELLOW, RED, ORANGE],
                ))
                fig_ent_pie = dark_layout(fig_ent_pie, "Entity Type Share", 300)
                st.plotly_chart(fig_ent_pie, use_container_width=True)

            # Per-type horizontal bars
            selected_type = st.selectbox("Explore entity type:", filtered_ents["label"].unique())
            type_ents = filtered_ents[filtered_ents["label"] == selected_type]["text"].value_counts().head(top_n_entities)
            fig_top = go.Figure(go.Bar(
                x=type_ents.values,
                y=type_ents.index,
                orientation="h",
                marker_color=GREEN,
                text=type_ents.values,
                textposition="outside",
            ))
            fig_top = dark_layout(fig_top, f"Top {selected_type} Entities", 300)
            fig_top.update_xaxes(gridcolor=GRID_COL)
            fig_top.update_yaxes(showgrid=False, autorange="reversed")
            st.plotly_chart(fig_top, use_container_width=True)

            # Entity co-occurrence network
            st.markdown("---")
            st.subheader("🕸️ Entity Co-occurrence Network")
            st.caption("Entities appearing in the same sentence are connected. Node size = frequency.")

            if "sentence" in ent_df.columns:
                sent_ents = ent_df.groupby("sentence")["text"].apply(list).reset_index()
                cooccur = Counter()
                node_freq = Counter()
                for _, row in sent_ents.iterrows():
                    ents = list(set(row["text"]))[:6]
                    for e in ents:
                        node_freq[e] += 1
                    for i in range(len(ents)):
                        for j in range(i+1, len(ents)):
                            pair = tuple(sorted([ents[i], ents[j]]))
                            cooccur[pair] += 1

                top_nodes = [n for n, _ in node_freq.most_common(20)]
                top_edges = [(a, b, c) for (a, b), c in cooccur.most_common(30)
                             if a in top_nodes and b in top_nodes]

                if top_edges:
                    import math
                    n_nodes = len(top_nodes)
                    angles = [2 * math.pi * i / n_nodes for i in range(n_nodes)]
                    pos = {n: (math.cos(a), math.sin(a)) for n, a in zip(top_nodes, angles)}

                    edge_x, edge_y = [], []
                    for a, b, _ in top_edges:
                        x0, y0 = pos[a]
                        x1, y1 = pos[b]
                        edge_x += [x0, x1, None]
                        edge_y += [y0, y1, None]

                    node_x = [pos[n][0] for n in top_nodes]
                    node_y = [pos[n][1] for n in top_nodes]
                    node_sizes = [10 + node_freq[n] * 8 for n in top_nodes]
                    node_colors = [node_freq[n] for n in top_nodes]

                    fig_net = go.Figure()
                    fig_net.add_trace(go.Scatter(
                        x=edge_x, y=edge_y,
                        mode="lines",
                        line=dict(color="#1E3A5F", width=1.5),
                        hoverinfo="none",
                    ))
                    fig_net.add_trace(go.Scatter(
                        x=node_x, y=node_y,
                        mode="markers+text",
                        text=top_nodes,
                        textposition="top center",
                        marker=dict(
                            size=node_sizes,
                            color=node_colors,
                            colorscale="Greens",
                            showscale=True,
                            colorbar=dict(title="Frequency"),
                            line=dict(color="#0A0F1E", width=2),
                        ),
                        hovertemplate="<b>%{text}</b><br>Frequency: %{marker.color}",
                    ))
                    fig_net = dark_layout(fig_net, "Entity Co-occurrence Network", 500)
                    fig_net.update_xaxes(showgrid=False, showticklabels=False, zeroline=False)
                    fig_net.update_yaxes(showgrid=False, showticklabels=False, zeroline=False)
                    fig_net.update_layout(showlegend=False)
                    st.plotly_chart(fig_net, use_container_width=True)
                else:
                    st.info("Not enough co-occurrences for network — try a larger document.")

            st.markdown("---")
            st.markdown("**Full Entity Table**")
            st.dataframe(
                filtered_ents[["text","label","sentence"]].rename(
                    columns={"text":"Entity","label":"Type","sentence":"Context"}
                ),
                use_container_width=True, hide_index=True,
            )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 4 — TOPICS + TREEMAP
    # ══════════════════════════════════════════════════════════════════════════
    with tab4:
        st.subheader("🗂️ ESG Topic Modelling")

        col_a, col_b = st.columns(2)
        with col_a:
            fig_bar = go.Figure(go.Bar(
                x=topic_sum["topic"],
                y=topic_sum["sentence_count"],
                marker_color=[TOPIC_COLORS.get(t, GREEN) for t in topic_sum["topic"]],
                text=topic_sum["sentence_count"],
                textposition="outside",
            ))
            fig_bar = dark_layout(fig_bar, "Sentences per Topic", 320)
            fig_bar.update_xaxes(tickangle=-30, showgrid=False)
            fig_bar.update_yaxes(gridcolor=GRID_COL)
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_b:
            fig_conf = go.Figure(go.Bar(
                x=topic_sum["topic"],
                y=topic_sum["avg_score"],
                marker_color=[TOPIC_COLORS.get(t, GREEN) for t in topic_sum["topic"]],
                text=[f"{v:.2f}" for v in topic_sum["avg_score"]],
                textposition="outside",
            ))
            fig_conf = dark_layout(fig_conf, "Avg Topic Confidence", 320)
            fig_conf.update_xaxes(tickangle=-30, showgrid=False)
            fig_conf.update_yaxes(gridcolor=GRID_COL, range=[0, 0.8])
            st.plotly_chart(fig_conf, use_container_width=True)

        # Treemap
        st.markdown("---")
        st.subheader("🌳 Topic Treemap")
        esg_topic_cross = df.groupby(["esg_category","topic"]).size().reset_index(name="count")
        fig_tree = px.treemap(
            esg_topic_cross,
            path=["esg_category","topic"],
            values="count",
            color="esg_category",
            color_discrete_map={
                "environmental": GREEN,
                "social":        BLUE,
                "governance":    PURPLE,
                "other":         TEXT_COL,
            },
        )
        fig_tree.update_layout(
            paper_bgcolor=PAPER_BG,
            font=dict(color="#F1F5F9"),
            height=420,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        fig_tree.update_traces(textfont=dict(color="#F1F5F9"))
        st.plotly_chart(fig_tree, use_container_width=True)

        # Topic summaries
        st.markdown("---")
        st.subheader("Topic Summaries")
        for topic, text in topic_sums.items():
            color = TOPIC_COLORS.get(topic, GREEN)
            st.markdown(
                f"<div style='border-left:4px solid {color}; padding:0.5rem 1rem; "
                f"margin:0.5rem 0; background:#111827; border-radius:0 8px 8px 0;'>"
                f"<strong style='color:{color}'>{topic}</strong><br>"
                f"<span style='color:#94A3B8; font-size:0.9rem'>{text[:300]}...</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.dataframe(
            df[["page","sentence","topic","topic_score","esg_category"]].rename(
                columns={"page":"Page","sentence":"Sentence","topic":"Topic",
                         "topic_score":"Confidence","esg_category":"ESG Category"}
            ),
            use_container_width=True, hide_index=True,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 5 — SEMANTIC SIMILARITY HEATMAP
    # ══════════════════════════════════════════════════════════════════════════
    with tab5:
        st.subheader("🧠 Sentence Semantic Similarity Heatmap")
        st.caption("Cosine similarity between sentence embeddings — brighter = more semantically similar")

        max_sents = st.slider("Number of sentences to compare", 5, min(30, len(df)), 15)
        topic_filter = st.selectbox("Filter by topic (optional):", ["All"] + list(df["topic"].unique()))

        if topic_filter != "All":
            heat_df = df[df["topic"] == topic_filter].head(max_sents)
            heat_embs = embeddings[heat_df.index]
        else:
            heat_df = df.head(max_sents)
            heat_embs = embeddings[:max_sents]

        from sklearn.metrics.pairwise import cosine_similarity
        sim_matrix = cosine_similarity(heat_embs)

        labels = [s[:40] + "..." if len(s) > 40 else s for s in heat_df["sentence"].tolist()]

        fig_heat = go.Figure(go.Heatmap(
            z=sim_matrix,
            x=labels,
            y=labels,
            colorscale="Greens",
            zmin=0, zmax=1,
            hovertemplate="Similarity: %{z:.3f}<extra></extra>",
            colorbar=dict(title="Cosine Similarity"),
        ))
        fig_heat = dark_layout(fig_heat, "Sentence Semantic Similarity Matrix", 600)
        fig_heat.update_xaxes(tickangle=-45, tickfont=dict(size=9))
        fig_heat.update_yaxes(tickfont=dict(size=9))
        st.plotly_chart(fig_heat, use_container_width=True)

        # Most similar pairs
        st.markdown("---")
        st.subheader("🔗 Most Similar Sentence Pairs")
        pairs = []
        for i in range(len(sim_matrix)):
            for j in range(i+1, len(sim_matrix)):
                pairs.append({
                    "Sentence A": labels[i],
                    "Sentence B": labels[j],
                    "Similarity": round(float(sim_matrix[i][j]), 4),
                })
        pairs_df = pd.DataFrame(pairs).nlargest(10, "Similarity")
        st.dataframe(pairs_df, use_container_width=True, hide_index=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 6 — SUMMARY
    # ══════════════════════════════════════════════════════════════════════════
    with tab6:
        st.subheader("📝 Extractive Document Summary")
        st.caption("Top sentences by keyword density × position weighting")

        from summariser import score_sentence
        if "importance_score" not in df.columns:
            df["importance_score"] = [
                score_sentence(s, i, len(df))
                for i, s in enumerate(df["sentence"].tolist())
            ]
        summary_df, _ = extractive_summary(df, n_sentences=n_summary)

        for _, row in summary_df.iterrows():
            score = row.get("importance_score", 0)
            topic = row.get("topic", "")
            color = TOPIC_COLORS.get(topic, GREEN)
            st.markdown(
                f"<div style='border-left:4px solid {color}; padding:0.6rem 1rem; "
                f"margin:0.4rem 0; background:#111827; border-radius:0 8px 8px 0;'>"
                f"<span style='color:{color}; font-size:0.78rem; font-weight:600'>"
                f"{topic} · Score {score:.1f}</span><br>"
                f"<span style='color:#F1F5F9'>{row['sentence']}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Importance score chart
        fig_imp = go.Figure(go.Bar(
            x=summary_df["importance_score"],
            y=[s[:50]+"..." for s in summary_df["sentence"]],
            orientation="h",
            marker_color=[TOPIC_COLORS.get(t, GREEN) for t in summary_df.get("topic", [GREEN]*len(summary_df))],
            text=[f"{v:.1f}" for v in summary_df["importance_score"]],
            textposition="outside",
        ))
        fig_imp = dark_layout(fig_imp, "Sentence Importance Scores", 350)
        fig_imp.update_xaxes(gridcolor=GRID_COL)
        fig_imp.update_yaxes(showgrid=False, autorange="reversed")
        st.plotly_chart(fig_imp, use_container_width=True)

        st.markdown("---")
        full_summary = " ".join(summary_df["sentence"].tolist())
        st.text_area("Full Summary Text", value=full_summary, height=200)

else:
    st.info("👈 Upload a PDF or click **Use Sample ESG Report** in the sidebar to begin.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**🔍 NER + Co-occurrence Network**\n\nExtracts org, money, date, location entities and maps their relationships")
    c2.markdown("**🧠 Semantic Similarity Heatmap**\n\nCosine similarity matrix across all sentences using sentence transformers")
    c3.markdown("**🌳 Topic Treemap + ESG Gauge**\n\nHierarchical topic visualisation + composite ESG score out of 100")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div class="footer">
    Stack: spaCy · Sentence Transformers · HuggingFace · Streamlit · Plotly · WordCloud &nbsp;·&nbsp;
    <a href="https://github.com/fahadamjad009/nlp2-esg-regulatory-intelligence" style="color:#10B981">GitHub ↗</a>
</div>
""", unsafe_allow_html=True)