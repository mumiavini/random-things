import networkx as nx
import plotly.graph_objects as go
import streamlit as st
from sentence_transformers import SentenceTransformer, util
from sklearn.metrics.pairwise import cosine_similarity

INITIAL_SENTENCES = [
    "My name is Vinicius", "My brother's name is Ronaldo",
    "Coding is hard", "I love Python", "Ducks are birds",
    "Birds can fly", "Time is money", "I hate LLMs",
    "I'm hungry", "Food is awesome", "Volvo is a GPTW",
    "Working is tiring", "Learning is healthy", "Curiosity killed the cat",
    "Testing is extensive", "Rome wasn't built in a day", "Practice makes perfect",
    "I love LLMs", "Mathematics require knowledge", "LLMs uses a lot of math"
]

# Mock failure report database (will come from a file in the future)
MOCK_FAILURE_REPORTS = [
    "During durability track testing, the vehicle drove over a crater, causing severe chassis impact and rupture of the exhaust system.",
    "The truck was undergoing testing and hit a pothole, damaging the underside of the chassis.",
    "Coolant temperature sensor failure resulting in engine block overheating.",
    "Muffler bracket rupture due to fatigue from excessive vibration at the rear of the cab.",
    "The driver reported power loss and excessive engine noise after 500 hours of continuous operation.",
]

st.set_page_config(page_title="Semantic Network", layout="wide")


@st.cache_resource(show_spinner="Loading multilingual model...")
def load_model():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


@st.cache_data(show_spinner="Computing embeddings...")
def compute_embeddings(sentences, _model):
    return _model.encode(list(sentences))


@st.cache_data(show_spinner="Encoding failure report database...")
def encode_report_database(reports, _model):
    return _model.encode(list(reports), convert_to_tensor=True)


def build_figure(sentences, similarity_matrix, threshold):
    G = nx.Graph()
    for i, sentence in enumerate(sentences):
        G.add_node(i, text=sentence)

    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            sim = similarity_matrix[i][j]
            if sim >= threshold:
                G.add_edge(i, j, weight=sim)

    positions = nx.spring_layout(G, seed=42)

    plot_data = []

    ghost_color_scale = go.Scatter(
        x=[None],
        y=[None],
        mode="markers",
        marker=dict(
            colorscale=[[0, "rgba(100, 150, 250, 0.05)"], [1, "rgba(100, 150, 250, 1)"]],
            cmin=0,
            cmax=1,
            showscale=True,
            colorbar=dict(
                title="<b>Similarity</b><br>(0 to 1)",
                thickness=20,
                tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
                outlinewidth=0,
            ),
        ),
        hoverinfo="none",
    )
    plot_data.append(ghost_color_scale)

    for edge in G.edges(data=True):
        source_node, target_node, edge_data = edge
        x0, y0 = positions[source_node]
        x1, y1 = positions[target_node]
        weight = edge_data["weight"]
        thickness = (weight - threshold) * 10 + 1

        plot_data.append(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                line=dict(width=thickness, color=f"rgba(100, 150, 250, {weight})"),
                hoverinfo="none",
                mode="lines",
            )
        )

    node_x, node_y, node_text = [], [], []
    for node in G.nodes():
        x, y = positions[node]
        node_x.append(x)
        node_y.append(y)
        node_text.append(G.nodes[node]["text"])

    plot_data.append(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="top center",
            hoverinfo="text",
            marker=dict(color="royalblue", size=22, line=dict(width=2, color="DarkSlateGrey")),
        )
    )

    fig = go.Figure(
        data=plot_data,
        layout=go.Layout(
            title="<br>Multilingual Semantic Network",
            height=900,
            showlegend=False,
            hovermode="closest",
            margin=dict(b=20, l=5, r=5, t=40),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            template="plotly_white",
        ),
    )
    return fig


if "sentences" not in st.session_state:
    st.session_state.sentences = list(INITIAL_SENTENCES)

st.title("Interactive Semantic Network")

with st.sidebar:
    st.header("Network Controls")
    threshold = st.slider("Similarity threshold", min_value=0.0, max_value=1.0, value=0.4, step=0.05)

    with st.form("add_sentence_form", clear_on_submit=True):
        new_sentence = st.text_input("New sentence")
        add_clicked = st.form_submit_button("Add to network")
        if add_clicked and new_sentence.strip():
            st.session_state.sentences.append(new_sentence.strip())

model = load_model()

tab_network, tab_search = st.tabs(["Semantic Network", "Semantic Search"])

with tab_network:
    embeddings = compute_embeddings(tuple(st.session_state.sentences), model)
    similarity_matrix = cosine_similarity(embeddings)

    fig = build_figure(st.session_state.sentences, similarity_matrix, threshold)
    st.plotly_chart(fig, width="stretch")

with tab_search:
    st.header("Mechanical Failure Semantic Search")
    st.caption("Describe the issue in your own words to find the most similar reports in the database.")

    report_embeddings = encode_report_database(MOCK_FAILURE_REPORTS, model)

    query = st.text_input("Describe the failure", placeholder="e.g. the exhaust pipe broke")
    search_clicked = st.button("Search", type="primary")

    if search_clicked:
        if not query.strip():
            st.warning("Please enter a description before searching.")
        else:
            query_embedding = model.encode(query, convert_to_tensor=True)
            scores = util.cos_sim(query_embedding, report_embeddings)[0]

            top_k = min(3, len(MOCK_FAILURE_REPORTS))
            top_results = scores.topk(top_k)

            st.subheader("Top Matches")
            for rank, (score, idx) in enumerate(zip(top_results.values, top_results.indices), start=1):
                similarity_pct = float(score) * 100
                report = MOCK_FAILURE_REPORTS[int(idx)]

                col_rank, col_metric = st.columns([3, 1])
                with col_rank:
                    st.markdown(f"**#{rank} match**")
                with col_metric:
                    st.metric(label="Similarity", value=f"{similarity_pct:.1f}%")

                st.progress(min(max(float(score), 0.0), 1.0))
                st.markdown(f"> {report}")
                st.divider()
