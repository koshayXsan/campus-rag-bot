import streamlit as st

from rag import answer, build_index, load_docs

st.set_page_config(page_title="CSULB Registrar Helper")
st.title("CSULB Registrar Helper")
st.caption("Unofficial student demo. Answers come from a few public CSULB pages "
           "and may be out of date, so always confirm on csulb.edu.")


@st.cache_resource
def get_index():
    return build_index(load_docs())


col = get_index()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            st.caption("Sources: " + ", ".join(m["sources"]))

if q := st.chat_input("Ask about deadlines, dropping classes, grades, refunds..."):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        with st.spinner("Searching the docs..."):
            text, sources = answer(col, q)
        st.markdown(text)
        if sources:
            st.caption("Sources: " + ", ".join(sources))

    st.session_state.messages.append({"role": "assistant", "content": text, "sources": sources})
