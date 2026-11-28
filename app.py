"""Streamlit entry point."""
import logging

import psycopg
import streamlit as st

from maintidoc.agent import PHOTO_NOTE, ask
from maintidoc.models import Models
from maintidoc.store import documents, figure_bytes, ingest, initialize


def display_error(exc):
    logging.getLogger(__name__).exception("Opération MaintiDoc interrompue")
    if isinstance(exc, psycopg.Error):
        st.error("PostgreSQL ou PGVector est indisponible. Vérifiez Docker Compose, le port et le fichier .env.")
    elif getattr(exc, "status_code", None) == 404:
        st.error("Modèle Ollama introuvable. Téléchargez les modèles configurés dans .env.")
    elif isinstance(exc, (ConnectionError, TimeoutError)) or type(exc).__module__.startswith("httpx"):
        st.error("Connexion à Ollama ou au dépôt de modèles impossible. Vérifiez le service local et le cache des modèles.")
    elif isinstance(exc, ValueError):
        st.error(str(exc))
    else:
        st.error(f"Traitement interrompu ({type(exc).__name__}). Vérifiez le PDF, Ollama et les modèles locaux. Consultez le terminal pour le détail.")


@st.cache_resource
def get_models():
    return Models()


@st.cache_resource
def setup_database():
    initialize()
    return True


def show_result(result, doc_id):
    answer, cited, matches, photo = result
    st.subheader("Réponse")
    st.text(answer)
    if photo:
        st.info(PHOTO_NOTE)
    ids = [node.node_id for node in cited if node.metadata["kind"] == "figure"]
    ids.extend(match.node.node_id for match in matches)
    images = figure_bytes(doc_id, ids)
    for node in cited:
        meta = node.metadata
        label = f"[{meta['document']}, p. {meta['page']}, {meta['kind']}]"
        with st.expander(label):
            st.text(node.text)
            if images.get(node.node_id):
                st.image(images[node.node_id])
    if matches:
        st.subheader("Correspondances visuelles possibles")
        for item in matches:
            node = item.node
            meta = node.metadata
            with st.expander(f"[{meta['document']}, p. {meta['page']}, figure]"):
                if images.get(node.node_id):
                    st.image(images[node.node_id])
                st.text(node.text)


st.set_page_config(page_title="MaintiDoc", page_icon="📘")
st.title("MaintiDoc")
st.caption("Assistant documentaire local pour les techniciens de maintenance.")
try:
    setup_database()
    models = get_models()
    with st.sidebar:
        st.header("Corpus")
        pdf = st.file_uploader("Déposer un PDF", type="pdf")
        if st.button("Indexer le PDF", disabled=pdf is None, type="primary"):
            st.session_state.pop("index_summary", None)
            with st.status("Indexation en cours", expanded=True) as status:
                try:
                    duplicate, warnings, counts = ingest(
                        pdf.getvalue(), pdf.name, models,
                        lambda message: status.update(label=message),
                    )
                    label = "PDF déjà indexé" if duplicate else "Indexation terminée"
                    status.update(label=label, state="complete", expanded=False)
                    st.session_state.index_summary = (label, counts)
                except Exception as exc:
                    status.update(label="Échec de l’indexation", state="error")
                    display_error(exc)
        if "index_summary" in st.session_state:
            label, counts = st.session_state.index_summary
            summary = ", ".join(f"{count} · {kind}" for kind, count in sorted(counts.items()))
            st.caption(f"{label} — {summary}")
        corpus = documents()
    if not corpus:
        st.info("Déposez un PDF et lancez son indexation pour poser une question.")
        st.stop()
    by_id = {doc["id"]: doc for doc in corpus}
    doc_id = st.sidebar.selectbox(
        "Document interrogé", list(by_id),
        format_func=lambda key: f"{by_id[key]['name']} · {key[:8]}",
    )
    for warning in by_id[doc_id]["warnings"]:
        st.sidebar.warning(warning)
    with st.form(f"question-{doc_id}"):
        question = st.text_area("Question", max_chars=1000)
        photo = st.file_uploader("Photo facultative", type=["png", "jpg", "jpeg", "webp"])
        submit = st.form_submit_button("Rechercher", type="primary")
    if submit:
        st.session_state.pop("answer", None)
        if not question.strip():
            st.warning("Saisissez une question.")
        elif photo and photo.size > 10 * 1024 * 1024:
            st.warning("La photo d?passe 10 Mo.")
        else:
            with st.spinner("Recherche dans le document sélectionné…"):
                data = photo.getvalue() if photo else None
                st.session_state.answer = (doc_id, (*ask(doc_id, question.strip(), data, models), bool(data)))
    saved = st.session_state.get("answer")
    if saved and saved[0] == doc_id:
        show_result(saved[1], doc_id)
except Exception as exc:
    display_error(exc)


