import networkx as nx
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network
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


NODE_COLOR = {
    "background": "#5b8def",
    "border": "#2f5fc4",
    "highlight": {"background": "#8fb3f5", "border": "#2f5fc4"},
}
FOCUS_COLOR = {
    "background": "#2ecc71",
    "border": "#1e8449",
    "highlight": {"background": "#58d68d", "border": "#1e8449"},
}


def build_network(sentences, similarity_matrix, threshold, focus_index=None):
    G = nx.Graph()
    for i, sentence in enumerate(sentences):
        G.add_node(i, text=sentence)

    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            sim = similarity_matrix[i][j]
            if sim >= threshold:
                G.add_edge(i, j, weight=sim)

    net = Network(height="800px", width="100%", bgcolor="#ffffff", font_color="#222222", cdn_resources="in_line")

    max_degree = max((degree for _, degree in G.degree()), default=0) or 1
    for node in G.nodes():
        text = G.nodes[node]["text"]
        label = text if len(text) <= 28 else text[:28].rstrip() + "…"
        degree = G.degree(node)
        size = 15 + (degree / max_degree) * 35
        is_focus = node == focus_index

        net.add_node(
            node,
            label=label,
            title=text,
            size=size + 10 if is_focus else size,
            color=FOCUS_COLOR if is_focus else NODE_COLOR,
            borderWidth=3 if is_focus else 2,
        )

    span = max(1 - threshold, 1e-6)
    for u, v, data in G.edges(data=True):
        weight = data["weight"]
        strength = (weight - threshold) / span
        net.add_edge(
            u,
            v,
            width=1 + strength * 6,
            color=f"rgba(91, 141, 239, {0.25 + strength * 0.65:.2f})",
            title=f"similarity: {weight:.2f}",
        )

    # net.set_options("""
    # {
    #   "physics": {
    #     "enabled": true,
    #     "solver": "barnesHut",
    #     "barnesHut": {
    #       "gravitationalConstant": -120000,
    #       "centralGravity": 0,
    #       "springLength": 250,
    #       "springConstant": 1.05,
    #       "damping": 4.15,
    #       "avoidOverlap": 3.9
    #     },
    #     "stabilization": {
    #       "enabled": true,
    #       "iterations": 300,
    #       "updateInterval": 25
    #     }
    #   },
    #   "interaction": {
    #     "hover": true,
    #     "tooltipDelay": 100,
    #     "navigationButtons": true,
    #     "keyboard": true
    #   },
    #   "nodes": {
    #     "shape": "dot",
    #     "font": {"size": 16, "face": "arial"}
    #   },
    #   "edges": {
    #     "smooth": {"type": "continuous"}
    #   }
    # }
    # """)
    
    net.show_buttons(filter_=['physics'])
    
    return net.generate_html()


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

    focus_options = ["None"] + [f"{i}: {s}" for i, s in enumerate(st.session_state.sentences)]
    focus_choice = st.selectbox("Focus sentence (highlight)", focus_options)
    focus_index = None if focus_choice == "None" else int(focus_choice.split(":", 1)[0])

model = load_model()

tab_network, tab_search = st.tabs(["Semantic Network", "Semantic Search"])

with tab_network:
    embeddings = compute_embeddings(tuple(st.session_state.sentences), model)
    similarity_matrix = cosine_similarity(embeddings)

    html_str = build_network(st.session_state.sentences, similarity_matrix, threshold, focus_index)
    components.html(html_str, height=1500, scrolling=True)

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
