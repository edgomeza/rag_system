import streamlit as st
# Importamos la configuración y los modelos directamente.
# Es necesario que config.py exista en el mismo directorio.
from config import QUERY_MODEL, GENERATION_MODEL 
# Importamos las funciones y la clase VectorRAGSystem
from rag_system import VectorRAGSystem 
import os
import sys

# ==============================================================================
# 1. INICIALIZACIÓN Y CACHÉ DEL SISTEMA RAG
# ==============================================================================

@st.cache_resource
def setup_expert_rag():
    """
    Inicializa y cachea el sistema RAG (Singleton).
    Intentamos cargar el vectorstore existente primero (force_rebuild=False).
    Si el vectorstore no existe, DocumentProcessor lo creará.
    """
    try:
        # La clase VectorRAGSystem ahora gestiona la carga/creación del vectorstore internamente.
        return VectorRAGSystem(force_rebuild=False)
    except FileNotFoundError as e:
        # Este error solo ocurre si el sistema no encuentra la ruta de documentos o chroma_db
        st.error(f"❌ Error al cargar el Vectorstore: {e}")
        st.warning("Ejecuta 'python setup_rag.py' una vez para construir la base de datos.")
        sys.exit() # Detiene la ejecución si el RAG no se puede inicializar
    except Exception as e:
        st.error(f"❌ Error crítico de inicialización: {e}")
        st.stop()


# Inicializar el sistema RAG y cachearlo
rag_expert = setup_expert_rag()

# ==============================================================================
# 2. CONFIGURACIÓN E INTERFAZ DE STREAMLIT
# ==============================================================================

# Configuración de la página
st.set_page_config(
    page_title="Sistema RAG - Profesor Experto en Programación de Bases de Datos",
    page_icon="👨🏻‍🏫",
    layout="wide"
)

# Título
st.title("👨🏻‍🏫 Sistema RAG - Profesor Experto en Programación de Bases de Datos")
st.divider()

# Inicializar el historial de chat
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar simplificado
with st.sidebar:
    st.header("📋 Información del Sistema")
    
    # Usar el método de la instancia cacheada
    retriever_info = rag_expert.get_retriever_info()
    
    st.markdown("**🔍 Retriever:**")
    st.info(f"Tipo: {retriever_info['tipo']}")
    
    st.markdown("**🤖 Modelos:**")
    st.info(f"Consultas: {QUERY_MODEL}\n\nRespuestas: {GENERATION_MODEL}")
    
    st.divider()
    
    if st.button("🗑️ Limpiar Chat", type="secondary", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Layout principal con columnas
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 💬 Chat")
    
    # Mostrar historial de mensajes
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

with col2:
    st.markdown("### 📄 Documentos Relevantes")
    
    # Mostrar documentos de la última consulta
    if st.session_state.messages:
        last_message = st.session_state.messages[-1]
        if last_message["role"] == "assistant" and "docs" in last_message:
            docs = last_message["docs"]
            
            if docs:
                for doc in docs:
                    with st.expander(f"📄 Fragmento {doc['fragmento']}", expanded=False):
                        st.markdown(f"**Fuente:** {doc['fuente']}")
                        st.markdown(f"**Página:** {doc['pagina']}")
                        st.markdown("**Contenido:**")
                        st.text(doc['contenido'])

# Input del usuario
if prompt := st.chat_input("Escribe tu consulta sobre programación de base de datos..."):
    # Se usa una copia para pasar el historial al modelo
    current_history = st.session_state.messages.copy() 
    
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Generar respuesta
    with st.spinner("🔍 Analizando..."):
        # Usar el método de la instancia cacheada
        response, docs = rag_expert.query_rag(prompt, history=current_history)
        
        st.session_state.messages.append({"role": "assistant", "content": response, "docs": docs})
    
    # Recargar para mostrar los nuevos mensajes
    st.rerun()

# Footer
st.divider()
st.markdown(
    "<div style='text-align: center; color: #666;'>👨🏻‍🏫 Profesor de PBD con RAG Híbrido Avanzado</div>", 
    unsafe_allow_html=True
)