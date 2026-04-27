from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os

load_dotenv()

pastaLocal = "local"

def criar_db():
    #Passo a passo para criacao do banco:
    #Carregar os documentos que serao enviados
    #Dividir os documentos em pedacos de textos(chunks)
    #Vetorizar os chunks com o processod e embedding (feito por IA para ler o texto e transformar em numeros)]
    
    documentos = carregarDocumentos()
    chunks = dividirChunks(documentos)
    vetorizar = vetorizarChunks(chunks)

def carregarDocumentos():
