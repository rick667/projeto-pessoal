import os
import sys
import glob
from dotenv import load_dotenv
import numpy as np
from openai import OpenAI

load_dotenv()
client = OpenAI()

def encontrar_pasta_dados() -> str:
    # Permite override via variável de ambiente
    env_dir = os.getenv('DATA_DIR')
    candidatos = []
    if env_dir:
        candidatos.append(env_dir)
    # Candidatos padrão relative ao CWD
    candidatos.extend([
        os.path.join(os.getcwd(), 'data'),
        os.path.join(os.getcwd(), 'venv', 'data'),
    ])
    for caminho in candidatos:
        if os.path.isdir(caminho):
            tem_txt = len(glob.glob(os.path.join(caminho, '*.txt'))) > 0
            if tem_txt:
                return caminho
    return ''


def ler_documentos(pasta: str):
    arquivos = glob.glob(os.path.join(pasta, '*.txt'))
    docs = {}
    for arq in arquivos:
        try:
            with open(arq, 'r', encoding='utf-8') as f:
                docs[arq] = f.read()
        except Exception as e:
            print(f"Aviso: não foi possível ler {arq}: {e}")
    return docs

def gerar_embeddings(textos):
    embeddings = {}
    for k, texto in textos.items():
        resp = client.embeddings.create(
            input=texto,
            model="text-embedding-3-small",
        )
        embeddings[k] = resp.data[0].embedding
    return embeddings

def buscar_documentos(pergunta, embeddings, textos, top_k: int = 2):
    resp = client.embeddings.create(
        input=pergunta,
        model="text-embedding-3-small",
    )
    pergunta_emb = np.array(resp.data[0].embedding, dtype=float)

    def cosine(a, b, eps=1e-8):
        a = np.array(a, dtype=float)
        b = np.array(b, dtype=float)
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + eps
        return float(np.dot(a, b) / denom)

    if not embeddings:
        return ''

    scores = {k: cosine(pergunta_emb, emb) for k, emb in embeddings.items()}
    if not scores:
        return ''
    # Seleciona top_k documentos
    melhores = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:max(1, top_k)]
    contexto = "\n\n".join([f"Arquivo: {os.path.basename(k)}\n{textos[k]}" for k, _ in melhores])
    return contexto

def gerar_resposta(pergunta, contexto):
    if not contexto:
        return "Não encontrei documentos relevantes. Verifique se a pasta de dados possui arquivos .txt."
    prompt = (
        "Você é um assistente que responde apenas com base no contexto fornecido. "
        "Se a resposta não estiver no contexto, diga que não encontrou.\n\n"
        f"Contexto:\n{contexto}\n\nPergunta: {pergunta}\nResposta concisa:"
    )
    resp = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()

def main():
    pasta = encontrar_pasta_dados()
    if not pasta:
        print("Nenhuma pasta de dados encontrada com arquivos .txt. Use a pasta ./data ou ./venv/data, ou defina DATA_DIR.")
        sys.exit(1)

    textos = ler_documentos(pasta)
    if not textos:
        print(f"Nenhum .txt encontrado em {pasta}.")
        sys.exit(1)

    print(f"Lendo documentos de: {pasta} (arquivos: {len(textos)})")
    print("Gerando embeddings dos documentos...")
    embeddings = gerar_embeddings(textos)
    if not embeddings:
        print("Falha ao gerar embeddings.")
        sys.exit(1)

    while True:
        try:
            pergunta = input("Digite sua pergunta (ou pressione Enter para sair): ")
        except (KeyboardInterrupt, EOFError):
            print("\nSaindo...")
            break
        if not pergunta.strip():
            break
        contexto = buscar_documentos(pergunta, embeddings, textos, top_k=2)
        resposta = gerar_resposta(pergunta, contexto)
        print("Resposta:", resposta)

if __name__ == "__main__":
    main()
