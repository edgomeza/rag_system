from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.retrievers import MultiQueryRetriever, EnsembleRetriever

from config import *
from prompts import *
from setup_rag import DocumentProcessor


class VectorRAGSystem:
    """Clase que encapsula el sistema RAG (Retrieval-Augmented Generation)."""

    def __init__(self, force_rebuild: bool = False):
        # 1. Cargar Vector Store
        processor = DocumentProcessor()

        self.vectorstore = processor.setup_rag_system(force_rebuild=force_rebuild) 
        
        if self.vectorstore is None:
            raise ValueError("No se pudo inicializar el vectorstore. Verifique la ruta de documentos.")

        # 2. Inicializar Modelos
        self.llm_queries = ChatGoogleGenerativeAI(model=QUERY_MODEL, temperature=0)
        self.llm_generation = ChatGoogleGenerativeAI(model=GENERATION_MODEL, temperature=0)

        # 3. Configurar Retrievers
        self.final_retriever = self._configure_retriever(self.llm_queries)
        
        # 4. Configurar Cadena RAG
        self.rag_chain = self._configure_rag_chain(self.llm_generation)

    def _configure_retriever(self, llm_queries):
        """Configura y combina los retrievers (MMR y Hybrid si está activado)."""
        
        # Retriever base (MMR)
        base_retriever = self.vectorstore.as_retriever(
            search_type = SEARCH_TYPE,
            search_kwargs = {
                "k": SEARCH_K,
                "lambda_mult": MMR_DIVERSITY_LAMBDA,
                "fetch_k": MMR_FETCH_K
            }
        )

        # Prompt personalizado para MultiQueryRetriever
        multi_query_prompt = PromptTemplate.from_template(MULTI_QUERY_PROMPT)

        # MultQueryRetriever con prompt personalizado
        mmr_multi_retriever = MultiQueryRetriever.from_llm(
            retriever=base_retriever,
            llm=llm_queries,
            prompt=multi_query_prompt
        )

        # Ensemble Retriever (Híbrido)
        if ENABLE_HYBRID_SEARCH:
            similarity_retriever = self.vectorstore.as_retriever(
                search_type = "similarity",
                search_kwargs = {"k": SEARCH_K}
            )
            ensemble_retriever = EnsembleRetriever(
                retrievers=[mmr_multi_retriever, similarity_retriever],
                weights=[0.7, 0.3], # mayor peso a MMR
                similarity_threshold = SIMILARITY_THRESHOLD
            )
            return ensemble_retriever
        else:
            return mmr_multi_retriever

    def _format_docs(self, docs):
        """Función para formatear y preprocesar los documentos recuperados."""
        formatted = []
        for i, doc in enumerate(docs, 1):
            # Asegura la compatibilidad con metadatos de PDF (source y page)
            header = f"[Fragmento {i}]"
            source = doc.metadata.get('source', 'No especificada').split('\\')[-1]
            page = doc.metadata.get('page', 'No especificada')
            header += f" - Fuente: {source} - Página: {page}"
            
            content = doc.page_content.strip()
            formatted.append(f"{header}\n{content}")
                    
        return "\n\n".join(formatted)

    def _configure_rag_chain(self, llm_generation):
        """Configura la cadena LCEL para el procesamiento de RAG."""
        prompt = PromptTemplate.from_template(RAG_TEMPLATE)

        # La cadena utiliza el retriever configurado y la función de formato
        rag_chain = (
            {
                "context": self.final_retriever | self._format_docs,
                "question": RunnablePassthrough()
            } 
            | prompt 
            | llm_generation 
            | StrOutputParser()
        )
        return rag_chain
    
    def _rerank_docs_with_llm(self, docs, question):
        """
        Utiliza el LLM (self.llm_queries) para asignar una puntuación de relevancia a los documentos.
        Luego, filtra por un umbral y ordena los documentos.
        """
        # El modelo de consulta (gemini-2.5-flash-lite) se usará para la puntuación.
        
        # Cargar el prompt de puntuación
        relevance_prompt = PromptTemplate.from_template(RELEVANCE_SCORE_PROMPT)

        # Cadena de puntuación
        relevance_chain = relevance_prompt | self.llm_queries | StrOutputParser()
        
        scored_docs = []
        MIN_RELEVANCE_SCORE = 6 # <--- Umbral de relevancia. AJUSTABLE.

        print(f"🔎 Iniciando Re-ranking de {len(docs)} documentos...")
        
        for doc in docs:
            try:
                # 1. Invocar la cadena para obtener la puntuación
                result = relevance_chain.invoke({
                    "document": doc.page_content, 
                    "question": question
                }).strip()
                
                # 2. Intentar convertir el resultado a un entero
                score = int(result) if result.isdigit() else 0
                
                # 3. Filtrar por el umbral
                if score >= MIN_RELEVANCE_SCORE:
                    # Guardar la puntuación en los metadatos y añadir a la lista
                    doc.metadata["relevance_score"] = score
                    scored_docs.append(doc)
                    
            except Exception as e:
                # Si hay un error, el documento se descarta (la puntuación implícita es 0)
                print(f"   -> Error al obtener puntuación: {e}. Descartado el fragmento.") 
        
        # 4. Ordenar los documentos restantes por puntuación (del más relevante al menos)
        scored_docs.sort(key=lambda x: x.metadata.get("relevance_score", 0), reverse=True)

        print(f"✅ Re-ranking finalizado. Documentos relevantes: {len(scored_docs)} (Score > {MIN_RELEVANCE_SCORE})")
        return scored_docs

    def query_rag(self, question, history: list = []):
        """
        Ejecuta una consulta RAG, maneja el historial y devuelve la respuesta y las fuentes.
        """
        try:
            # 1. Crear el contexto del chat a partir del historial
            chat_context = ""
            if history:
                chat_context = "HISTORIAL DEL CHAT:\n"
                for msg in history:
                    if msg.get("role") == "user":
                        chat_context += f"Tú: {msg['content']}\n"
                    elif msg.get("role") == "assistant":
                        chat_context += f"Asistente: {msg['content']}\n"
                chat_context += "\n"

            # 2. Combinar historial y pregunta actual
            full_query = chat_context + f"PREGUNTA ACTUAL: {question}"
            
            # A. Obtener documentos de la consulta original (para re-ranking y visualización)
            initial_docs = self.final_retriever.invoke(question)

            # B. Re-ranking: Filtrar los documentos
            # Si hay historial, usamos la pregunta original (no el full_query) para el reranking
            reranked_docs = self._rerank_docs_with_llm(initial_docs, question)
            
            # C. Crear la cadena de contexto formateado para el LLM con los docs filtrados
            context = self._format_docs(reranked_docs)

            # 3. Obtener la respuesta usando la consulta completa
            # Crear una nueva cadena LCEL que solo procese la pregunta y el contexto ya filtrado
            prompt = PromptTemplate.from_template(RAG_TEMPLATE)
            
            # Ejecutar la generación con el contexto filtrado
            response_chain = (
                {
                    "context": lambda x: context,  # Usar el contexto ya filtrado
                    "question": RunnablePassthrough()
                } 
                | prompt 
                | self.llm_generation 
                | StrOutputParser()
            )
            
            response = response_chain.invoke(full_query)

            # 4. Formatear los documentos (usando los reranked_docs)
            docs_info = []
            # Usamos reranked_docs para mostrar solo los fragmentos que realmente se usaron
            for i, doc in enumerate(reranked_docs[:SEARCH_K], 1): 
                doc_info = {
                    "fragmento": i,
                    "contenido": doc.page_content[:1000] + "..." if len(doc.page_content) > 1000 else doc.page_content,
                    "fuente": doc.metadata.get('source', 'No especificada').split('\\')[-1],
                    "pagina": doc.metadata.get('page', 'No especificada')
                }
                docs_info.append(doc_info)

            return response, docs_info
        
        except Exception as e:
            error_msg = f"Error al procesar la consulta: {str(e)}"
            return error_msg, []
    
    def get_retriever_info(self):
        """Obtiene información sobre la configuración del retriever."""
        return {
            "tipo": f"{SEARCH_TYPE.upper()} + MultiQuery" + (" + Hybrid" if ENABLE_HYBRID_SEARCH else ""),
            "documentos": SEARCH_K,
            "diversidad": MMR_DIVERSITY_LAMBDA,
            "candidatos": MMR_FETCH_K,
            "umbral": SIMILARITY_THRESHOLD if ENABLE_HYBRID_SEARCH else None
        }