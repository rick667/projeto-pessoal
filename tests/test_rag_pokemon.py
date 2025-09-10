import os
import tempfile
import types
import builtins
from unittest import mock
import pytest

# Importa o módulo a ser testado
import importlib

MODULE_PATH = "/home/richard/Área de Trabalho/projetos/projeto-pessoal/rag_pokemon.py"

spec = importlib.util.spec_from_file_location("rag_pokemon", MODULE_PATH)
rag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag)


def test_encontrar_pasta_dados_prefere_DATA_DIR(tmp_path, monkeypatch):
    # cria estrutura fake com arquivos .txt
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    p = data_dir / "poke.txt"
    p.write_text("Charmander é do tipo Fogo.", encoding="utf-8")

    monkeypatch.setenv("DATA_DIR", str(data_dir))
    found = rag.encontrar_pasta_dados()
    assert found == str(data_dir)


def test_ler_documentos_le_txt(tmp_path):
    p = tmp_path / "pokemons.txt"
    texto = "Squirtle possui a habilidade Torrente."
    p.write_text(texto, encoding="utf-8")

    docs = rag.ler_documentos(str(tmp_path))
    assert len(docs) == 1
    # chave é o caminho completo
    only_key = next(iter(docs.keys()))
    assert docs[only_key] == texto


@mock.patch.object(rag, 'client')
def test_gerar_embeddings_cria_por_arquivo(mock_client, tmp_path):
    # prepara textos
    docs = {
        str(tmp_path / "a.txt"): "Charmander é fogo",
        str(tmp_path / "b.txt"): "Squirtle é água",
    }
    # mock da resposta do embeddings
    class EmbData:
        def __init__(self, emb):
            self.embedding = emb
    class EmbResp:
        def __init__(self, emb):
            self.data = [EmbData(emb)]
    mock_client.embeddings.create.side_effect = [
        EmbResp([0.1, 0.2]),
        EmbResp([0.2, 0.3]),
    ]

    embs = rag.gerar_embeddings(docs)
    assert set(embs.keys()) == set(docs.keys())
    assert embs[list(docs.keys())[0]] == [0.1, 0.2]
    assert embs[list(docs.keys())[1]] == [0.2, 0.3]


@mock.patch.object(rag, 'client')
def test_buscar_documentos_topk_concatena(mock_client, tmp_path):
    # mock embeddings da pergunta
    class EmbData:
        def __init__(self, emb):
            self.embedding = emb
    class EmbResp:
        def __init__(self, emb):
            self.data = [EmbData(emb)]
    mock_client.embeddings.create.return_value = EmbResp([1.0, 0.0])

    textos = {
        str(tmp_path / "a.txt"): "Charmander é do tipo Fogo.",
        str(tmp_path / "b.txt"): "Squirtle possui a habilidade Torrente.",
        str(tmp_path / "c.txt"): "Bulbasaur é do tipo Grama/Veneno.",
    }
    # embeddings simulados (já no dicionário)
    embeddings = {
        list(textos.keys())[0]: [0.9, 0.0],
        list(textos.keys())[1]: [0.5, 0.0],
        list(textos.keys())[2]: [0.1, 0.0],
    }

    contexto = rag.buscar_documentos("qual pokemon de fogo?", embeddings, textos, top_k=2)
    assert "Charmander" in contexto
    assert "Squirtle" in contexto or "Bulbasaur" in contexto  # segundo melhor


@mock.patch.object(rag, 'client')
def test_gerar_resposta_quando_sem_contexto(mock_client):
    resp = rag.gerar_resposta("pergunta", "")
    assert "Não encontrei documentos relevantes" in resp


@mock.patch.object(rag, 'client')
def test_gerar_resposta_chama_llm(mock_client):
    class ChoiceMsg:
        def __init__(self, content):
            self.content = content
    class Choice:
        def __init__(self, content):
            self.message = types.SimpleNamespace(content=content)
    class ChatResp:
        def __init__(self, content):
            self.choices = [Choice(content)]

    mock_client.chat.completions.create.return_value = ChatResp("O Charmander é do tipo fogo.")

    out = rag.gerar_resposta("qual pokemon de fogo?", "Contexto: Charmander é do tipo Fogo.")
    assert "Charmander" in out


@mock.patch.object(rag, 'client')
def test_main_fluxo_basico(mock_client, tmp_path, monkeypatch, capsys):
    # cria pasta de dados temporária
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "pokemons.txt").write_text("Charmander é do tipo Fogo.", encoding="utf-8")

    # força DATA_DIR
    monkeypatch.setenv("DATA_DIR", str(data_dir))

    # mock embeddings p/ documento e pergunta
    class EmbData:
        def __init__(self, emb):
            self.embedding = emb
    class EmbResp:
        def __init__(self, emb):
            self.data = [EmbData(emb)]
    # primeiro: gerar_embeddings (1 chamada), depois: buscar_documentos (1 chamada)
    mock_client.embeddings.create.side_effect = [
        EmbResp([0.9, 0.0]),  # doc
        EmbResp([1.0, 0.0]),  # pergunta
    ]

    # mock chat completion
    class Choice:
        def __init__(self, content):
            self.message = types.SimpleNamespace(content=content)
    class ChatResp:
        def __init__(self, content):
            self.choices = [Choice(content)]
    mock_client.chat.completions.create.return_value = ChatResp("O Charmander é do tipo fogo.")

    # simula input do usuário e depois Enter para sair
    inputs = iter(["qual pokemon de fogo?", ""]) 
    monkeypatch.setattr('builtins.input', lambda prompt='': next(inputs))

    # executa main
    rag.main()

    captured = capsys.readouterr()
    assert "Lendo documentos de" in captured.out
    assert "Gerando embeddings" in captured.out
    assert "Resposta:" in captured.out
