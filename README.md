# Claims Policy Matcher

Plataforma de casamento semântico entre sinistros e apólices, com score de
fraude, inspirada em fluxos reais de seguradoras: um sinistro chega com uma
descrição em texto livre, precisa ser associado à apólice correta e avaliado
quanto ao risco de fraude antes de seguir para análise humana.

## Problema resolvido

Numa seguradora, sinistros nem sempre chegam com o número de apólice correto
(erro de digitação, canal externo, formulário incompleto). Este projeto:

1. Casa o sinistro à apólice certa — por número exato quando informado, ou
   por similaridade semântica entre a descrição do sinistro e a cobertura
   contratada, quando não.
2. Avalia o risco de fraude combinando regras de negócio objetivas (valor
   acima do limite contratado, sinistro fora da vigência, rajada de
   sinistros na mesma apólice, nome do reclamante divergente do titular) com
   um modelo de regressão logística treinado sobre esses sinais.
3. Expõe tudo via API REST (FastAPI) com persistência em SQLite.

## Funcionalidades

- Cadastro de apólices (`POST /policies`) e sinistros (`POST /claims`).
- Casamento semântico via TF-IDF implementado do zero (sem dependência de
  modelo de embeddings pesado ou API paga de LLM).
- Score de fraude com regressão logística implementada do zero (gradiente
  descendente com regularização L2), combinada com flags de regras de
  negócio.
- Consulta de sinistros por apólice, histórico e avaliação de fraude.

## Arquitetura

```
src/claims_matcher/
├── tfidf.py       # TF-IDF e similaridade de cosseno, do zero
├── logistic.py    # Regressão logística via gradiente descendente, do zero
├── matching.py     # Casamento exato (nº apólice) e semântico (TF-IDF)
├── fraud.py        # Regras de negócio + modelo de ML combinados
├── storage.py      # Repositório SQLite (apólices, sinistros, avaliações)
└── api.py          # API REST (FastAPI)
```

Nenhuma dependência externa de runtime além de FastAPI/Pydantic/Uvicorn: o
TF-IDF e a regressão logística são implementados com Python puro
(`math`, `re`, `unicodedata`, `difflib`, `sqlite3` da biblioteca padrão).

## Sobre o modelo de fraude

O classificador de fraude é treinado sobre um **dataset sintético embutido**
no código (`fraud.py::_bootstrap_dataset`), construído a partir de padrões de
fraude conhecidos no mercado de seguros (sinistro perto do limite de
cobertura logo após a contratação, rajada de sinistros na mesma apólice,
nome do reclamante divergente do titular). **Isso não é um dataset real de
sinistros** — é um substituto didático e determinístico, documentado aqui
para que fique claro desde o início. Em produção, o `_bootstrap_dataset()`
seria substituído por dados históricos reais e rotulados.

## Pré-requisitos

- Python 3.11+
- (opcional) Docker e Docker Compose

## Instalação

```bash
pip install -r requirements.txt
```

## Execução

```bash
# API em modo desenvolvimento, banco em memória
uvicorn claims_matcher.api:app --app-dir src --reload
```

Ou com Docker (persistência em volume):

```bash
docker compose up --build
```

A API sobe em `http://localhost:8000`. Documentação interativa em
`http://localhost:8000/docs`.

## Exemplo de uso

```bash
curl -X POST http://localhost:8000/policies -H "Content-Type: application/json" -d '{
  "policy_number": "POL-AUTO-1",
  "holder_name": "Maria Silva",
  "coverage_description": "colisao de veiculo, danos materiais na via",
  "coverage_limit": 50000,
  "start_date": "2024-01-01",
  "end_date": "2025-01-01"
}'

curl -X POST http://localhost:8000/claims -H "Content-Type: application/json" -d '{
  "policy_number": "POL-AUTO-1",
  "claimant_name": "Maria Silva",
  "description": "colisao de veiculo na via expressa",
  "amount": 5000,
  "claim_date": "2024-06-01"
}'
```

## Endpoints

| Método | Rota | Descrição |
|---|---|---|
| POST | `/policies` | Cadastra apólice |
| GET | `/policies/{policy_number}` | Consulta apólice |
| GET | `/policies/{policy_number}/claims` | Lista sinistros da apólice |
| POST | `/claims` | Registra sinistro, casa com apólice e avalia fraude |
| GET | `/claims/{claim_id}` | Consulta sinistro |
| GET | `/claims/{claim_id}/assessment` | Consulta avaliação de fraude |
| GET | `/health` | Verificação de disponibilidade |

## Testes

```bash
pytest
```

Os testes exercitam lógica real: similaridade de cosseno entre documentos
idênticos e disjuntos, ponderação IDF, convergência da regressão logística
num dataset linearmente separável, cada regra de fraude isoladamente
(limite excedido, fora de vigência, velocidade, nome divergente,
inconsistência de descrição), round-trip de persistência no SQLite, e os
fluxos completos da API via `TestClient`.

## Limitações conhecidas

- O modelo de fraude usa dados sintéticos (ver seção acima); não deve ser
  usado como está para decisões reais de negócio.
- O casamento semântico (TF-IDF) é mais simples que embeddings densos de um
  LLM; funciona bem para vocabulário de domínio fechado (termos de seguros),
  mas não captura sinônimos distantes sem normalização explícita no corpus.
- `coverage_limit` e `amount` são tratados como valores em uma única moeda;
  não há suporte a múltiplas moedas.
- Sem autenticação/autorização na API — fora do escopo deste projeto.

## Licença

MIT — ver [LICENSE](LICENSE).
