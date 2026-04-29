from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

CAMINHO_DB = "../database"  # relativo à pasta App/

PROMPT_TEMPLATE = """
Responda a pergunta do usuário:
{pergunta}

Com base nessas informações:
{base_conhecimento}

Se você não encontrar a resposta nas informações fornecidas, diga: "Não sei te responder isso."
"""

async def buscar_resposta(pergunta: str) -> str | None:
    # Carregar banco
    embeddings = OpenAIEmbeddings()
    db = Chroma(persist_directory=CAMINHO_DB, embedding_function=embeddings)

    # Buscar trechos relevantes
    resultados = db.similarity_search_with_relevance_scores(pergunta)

    if not resultados or resultados[0][1] < 0.7:
        return None  # router vai transformar isso em 404

    # Montar contexto
    base_conhecimento = "\n\n-----\n\n".join(
        r[0].page_content for r in resultados
    )

    # Chamar o LLM
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    mensagens = prompt.invoke({"pergunta": pergunta, "base_conhecimento": base_conhecimento})

    modelo = ChatOpenAI(model="gpt-3.5-turbo")
    resposta = modelo.invoke(mensagens)

    return resposta.content