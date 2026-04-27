CAMINHO_DB = "database"
from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

prompt_template = """
    Responda a pergunta do usuário:
     {pergunta}

    com base nessas informações:
    {base_conhecimento}

    Se você não encontrar a resposta para a pergunta do usuário nessas informações, responda, Não sei te responder isso.
    """

def perguntar ():
    pergunta = input("Escreva sua pergunta: ")

    #Carregar banco de dados
    funcao_embbeding = OpenAIEmbeddings()
    db = Chroma(persist_directory=CAMINHO_DB, embedding_function=funcao_embbeding)

    #Comparar a pergunta do usuario com (embbeding) com as informacoes do banco de dados
    resultados = db.similarity_search_with_relevance_scores (pergunta)#Funcao que retorna uma nota de relevancia da similaridade entre a pergunta que esta sendo feita com o vetor encontrado no DB
    if len(resultados) == 0 or resultados[0][1] < 0.7:
        print("Não encontrou nenhuma informacao satisfatoria na base")
        return
    
    textos_resultado = []
    for resultado in resultados:
        texto = resultado[0].page_content
        textos_resultado.append(texto)

    base_conhecimento = "\n\n-----\n\n".join(textos_resultado) #.join junta os elementos da lista com o separador "/n/n-----/n/n"

    prompt = ChatPromptTemplate.from_template(prompt_template)
    prompt = prompt.invoke({"pergunta":pergunta, "base_conhecimento": base_conhecimento})
    
    modelo = ChatOpenAI(model="gpt-3.5-turbo")
    texto_resposta = modelo.invoke(prompt)
    print("Resposta da IA: ", texto_resposta)

perguntar()