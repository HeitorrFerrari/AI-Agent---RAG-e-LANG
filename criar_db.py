from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

print("Chave carregada:", os.getenv("OPENAI_API_KEY"))

pastaLocal = "base"

def criar_db():
    #Passo a passo para criacao do banco:
    #Carregar os documentos que serao enviados
    #Dividir os documentos em pedacos de textos(chunks)
    #Vetorizar os chunks com o processod e embedding (feito por IA para ler o texto e transformar em numeros)]
    
    documentos = carregarDocumentos()
    chunks = dividirChunks(documentos)
    vetorizarChunks(chunks)

def carregarDocumentos():
    carregador = PyPDFDirectoryLoader(pastaLocal)
    documentos = carregador.load()
    return documentos

def dividirChunks(documentos):
    separador_documento = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=500,
        length_function=len,
        add_start_index=True #Verifica a distancia e o tamanho entre os chunks que foram buscados
    )
    chunks = separador_documento.split_documents(documentos)
    print(len(chunks))
    return chunks

def vetorizarChunks(chunks):
    database = Chroma.from_documents(chunks, OpenAIEmbeddings(), persist_directory="database")
    print("Banco de dados criado")

if __name__ == "__main__":
    criar_db()