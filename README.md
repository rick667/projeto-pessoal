# RAG Pokémon — Perguntas & Respostas com IA

## Visão geral
Mini sistema de Perguntas & Respostas (RAG simplificado) sobre Pokémon. Lê arquivos `.txt` com informações, encontra o contexto relevante via embeddings + similaridade e gera a resposta com uma LLM.

## Arquitetura e decisões
- Leitura de documentos: todos os `.txt` da pasta de dados.
- Localização da pasta de dados (ordem):
  1. `DATA_DIR` (variável de ambiente)
  2. `./data`
  3. `./venv/data`
- Embeddings: OpenAI `text-embedding-3-small` (bom custo/benefício para RAG leve).
- Similaridade: cosseno (`numpy`) entre embedding da pergunta e dos documentos.
- Seleção de contexto: top-k (2) documentos mais similares, concatenados no prompt.
- LLM de resposta: `gpt-3.5-turbo` com temperatura baixa (0.2) e instrução para responder apenas com o contexto.
- Robustez: mensagens claras quando não há documentos; tratamento de saída; fallback de pastas.
- Testes: `pytest` com mocks da API OpenAI; cobre funções e fluxo do `main`.

## Estrutura
- `rag_pokemon.py` — script principal (RAG end-to-end)
- `requirements.txt` — dependências
- `tests/test_rag_pokemon.py` — testes unitários
- `.env` — variáveis de ambiente (não comitar)
- `.env.example` — exemplo de configuração

## Pré-requisitos
- Python 3.9+
- Conta e chave de API na OpenAI

## Configuração
1) (Opcional) Ambiente virtual
```zsh
python -m venv venv
source venv/bin/activate
```

2) Instale as dependências
```zsh
pip install -r requirements.txt
```

3) Crie e preencha seu `.env`
- Copie o exemplo:
```zsh
cp .env.example .env
```
- Edite `.env` e informe sua chave `OPENAI_API_KEY`.

## Onde colocar os dados
- Coloque seus `.txt` em uma das opções:
  - `./venv/data`
  - Qualquer pasta e defina `DATA_DIR=/caminho/para/pasta` no `.env`

Exemplo de conteúdo:
```
Charmander é do tipo Fogo e possui a habilidade Chama.
Squirtle possui a habilidade Torrente e é do tipo Água.
```

## Como executar
```zsh
python rag_pokemon.py
```
- O script vai ler os `.txt`, gerar embeddings e pedir sua pergunta:
```
Digite sua pergunta (ou pressione Enter para sair): qual pokemon é de fogo?
Resposta: O Charmander é do tipo fogo.
```

## Como testar
```zsh
pytest -q
```

## Configurações avançadas
- `DATA_DIR`: força a pasta de dados (ex.: `DATA_DIR=./data`).
- `top_k`: quantidade de documentos no contexto (default 2). Altere o parâmetro `top_k` na chamada de `buscar_documentos()` dentro do `main`.

## Decisões técnicas
- `text-embedding-3-small`: embeddings baratos e adequados para similaridade.
- Similaridade por cosseno (`numpy`): simples e eficiente para poucas dezenas de documentos.
- Prompt restritivo: evita alucinações pedindo respostas apenas a partir do contexto.
- Testes com mocks: garantem comportamento sem chamadas reais à API.

## Troubleshooting
- "Nenhuma pasta de dados encontrada": crie `./data` ou defina `DATA_DIR` e adicione `.txt`.
- Erros de API: verifique `OPENAI_API_KEY` no `.env` e conectividade.
- Unicode/encoding: garanta `UTF-8` nos arquivos `.txt`.
