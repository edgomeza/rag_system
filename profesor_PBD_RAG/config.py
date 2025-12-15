import os
from dotenv import load_dotenv

# Cargar variables de entorno desde archivo .env
load_dotenv()

# ========================================================================
# CONFIGURACIÓN DE API - GEMINI
# ========================================================================
# Obtener la API Key desde variable de entorno
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Validar que la API Key esté configurada
if not GOOGLE_API_KEY:
    raise ValueError(
        "❌ GOOGLE_API_KEY no encontrada. "
        "Por favor, configura la variable de entorno GOOGLE_API_KEY "
        "o créala en un archivo .env en la raíz del proyecto."
    )

# Configurar la API Key para Google Generative AI
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

# ========================================================================
# CONFIGURACIÓN DE MODELOS
# ========================================================================
EMBEDDING_MODEL = "gemini-embedding-001"
QUERY_MODEL = "gemini-2.5-flash-lite"
GENERATION_MODEL = "gemini-2.5-flash"

# ========================================================================
# CONFIGURACIÓN DE RUTAS
# ========================================================================
# Configuración de la ruta de los documentos
# TODO: DOCS_PATH = <Ruta a los documentos>

# Configuración del vector store
# TODO: CHROMA_DB_PATH = <Ruta a la base de datos de chroma>

# ========================================================================
# CONFIGURACIÓN DEL RETRIEVER
# ========================================================================
SEARCH_TYPE = "mmr"
MMR_DIVERSITY_LAMBDA = 0.6 
MMR_FETCH_K = 20
SEARCH_K = 2

# Configuración alternativa para retriever híbrido
ENABLE_HYBRID_SEARCH = True
SIMILARITY_THRESHOLD = 0.85