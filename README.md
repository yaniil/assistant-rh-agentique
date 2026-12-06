# Assistant RH agentique

**En bref**
- Un assistant interne qui répond aux questions des salariés (congés, absences, règles internes) à partir des documents RH de l'entreprise, en citant ses sources.
- Il peut aussi agir : consulter un solde de congés, déposer une demande d'absence ou ouvrir un ticket RH, puis prévenir le manager par mail.
- Il vérifie que chaque réponse cite un document réellement trouvé ; sinon il recommence ou signale la réponse comme non vérifiée.

**TL;DR (EN)** — Internal HR assistant: RAG over company HR documents with cited sources, and a LangGraph agent that checks leave balances, files leave requests and opens HR tickets (n8n notifications), with citation checks and prompt-injection guards. FastAPI, Streamlit, Docker, CI.

---

Assistant interne qui répond aux questions des salariés à partir des **documents RH de l'entreprise** (RAG avec citation des sources) et qui **passe à l'action** via appel d'outils : consultation du solde de congés, dépôt d'une demande d'absence, création d'un ticket RH. Les actions déclenchent un **workflow n8n** (mail au manager, mail à l'équipe RH).

**Stack :** Python · LangGraph · Mistral (chat + `mistral-embed`) · ChromaDB · n8n · FastAPI · Streamlit · Docker · pytest · GitHub Actions

**LLM interchangeable :** Mistral (par défaut), Claude, OpenAI ou Groq, en changeant une variable dans `.env`.

> Les documents (`data/docs`) et les salariés (`data/hris.json`) décrivent une entreprise fictive, *Altéa Conseil*.

## Fonctionnalités

- **RAG sur la base documentaire RH** : les documents Markdown sont découpés par section, vectorisés (Mistral `mistral-embed`) et indexés dans **ChromaDB**. Chaque extrait possède un identifiant citable (`conges#4`) que la réponse doit mentionner.
- **Agent LangGraph** qui choisit entre 4 outils :
  | Outil | Rôle |
  |---|---|
  | `search_hr_documents` | recherche sémantique dans la base RH |
  | `get_leave_balance` | solde CP / RTT du salarié, demandes en attente déduites |
  | `submit_leave_request` | demande d'absence : calcul des jours ouvrés (week-ends et jours fériés français exclus), contrôle du solde, notification n8n |
  | `create_hr_ticket` | escalade vers l'équipe RH quand les documents ne suffisent pas |
- **Vérification des citations** : après chaque réponse, un nœud du graphe vérifie que la réponse cite au moins un extrait lorsqu'elle s'appuie sur les documents, et **uniquement des extraits réellement récupérés**. Sinon l'agent est relancé avec un retour correctif ; en cas de nouvel échec, la réponse est marquée « non vérifiée ».
- **Garde-fous**
  - détection d'injection de prompt dans la question **avant tout appel au LLM**, et filtrage des extraits suspects dans la base documentaire ;
  - l'identité du salarié n'est **jamais un argument du LLM** : elle est injectée par l'API dans la configuration d'exécution, l'agent ne peut donc agir que pour le salarié connecté ;
  - conversations cloisonnées par salarié (`thread_id` préfixé par l'identifiant) ;
  - confirmation explicite demandée avant toute action ; erreurs métier (solde insuffisant, date passée…) renvoyées à l'agent pour qu'il les explique.
- **Workflow n8n** (`n8n/hr_actions_workflow.json`) : webhook → aiguillage selon l'événement → mail au manager (demande de congé) ou à l'équipe RH (ticket).

## Architecture

```mermaid
flowchart LR
    U[Salarié<br/>Streamlit / API] --> API[FastAPI /chat]
    API --> G

    subgraph G[Graphe LangGraph]
        direction TB
        IN[guard_input<br/>anti-injection] -->|ok| AG[agent<br/>Mistral + tool calling]
        IN -->|bloqué| END1([refus])
        AG -->|appel d'outil| T[tools]
        T --> AG
        AG -->|réponse| V[verify_citations]
        V -->|citation manquante<br/>ou inventée| AG
        V -->|ok| END2([réponse + sources])
    end

    T --> C[(ChromaDB<br/>documents RH)]
    T --> S[(SIRH simulé)]
    T -->|webhook| N[n8n] --> M[Mails manager / RH]
```

## Démarrage rapide

### En local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui,all-providers]"
cp .env.example .env   # choisir LLM_PROVIDER et renseigner sa clé API
assistant-rh ingest    # indexe data/docs dans ChromaDB
assistant-rh chat --employee E001
```

API et interface :

```bash
uvicorn hr_assistant.api:app --reload          # http://localhost:8000/docs
streamlit run app/streamlit_app.py             # http://localhost:8501
```

### Avec Docker Compose (API + interface + n8n)

```bash
cp .env.example .env   # choisir LLM_PROVIDER et renseigner sa clé API
docker compose up --build
```

- Interface : http://localhost:8501 — API : http://localhost:8000/docs — n8n : http://localhost:5678
- Dans n8n : *Import from file* → `n8n/hr_actions_workflow.json`, configurer les identifiants SMTP des deux nœuds mail, puis activer le workflow.

### Exemple d'appel (réponse indicative, dépend du modèle)

```bash
curl -s localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"employee_id": "E001", "message": "Combien de jours de télétravail ai-je par semaine ?"}'
```

```json
{
  "answer": "Vous pouvez télétravailler jusqu'à 2 jours par semaine, le mardi étant un jour de présence obligatoire sur site [teletravail#1].",
  "sources": [{"id": "teletravail#1", "title": "Charte télétravail — Altéa Conseil › Nombre de jours", "source": "teletravail.md", "score": 0.83}],
  "actions": [],
  "blocked": false,
  "verified": true
}
```

Exemple de parcours agentique :

> **Salarié :** Il me reste combien de CP ? Je voudrais poser du 21 au 24 décembre.
> **Assistant :** Il vous reste 18 jours de CP. Du 21 au 24 décembre, cela représente 4 jours ouvrés. Le délai de prévenance pour 3 jours ou plus est de 15 jours [conges#2]. Je soumets la demande ?
> **Salarié :** Oui.
> **Assistant :** C'est fait : demande DC-0001 transmise à votre manager, qui a 5 jours ouvrés pour répondre [conges#2].

## Tests

```bash
pytest -q
```

51 tests, **sans clé API ni réseau** : le LLM est remplacé par un modèle scénarisé (`tests/fakes.py`) qui rejoue des appels d'outils, et les embeddings par un encodeur local par hachage. Ils couvrent :

- la qualité de la recherche (le bon extrait dans le top 3 pour des questions types) ;
- le graphe complet : réponse citée, relance si citation absente, signalement si citation inventée, blocage d'injection avant le LLM ;
- les actions : demande de congé (jours ouvrés, fériés, solde avec demandes en attente), erreurs métier, ticket, événement n8n envoyé ;
- l'isolation des données et des conversations entre salariés ;
- l'API FastAPI, le client webhook n8n et le choix du fournisseur de LLM.

La CI GitHub Actions exécute `ruff`, les tests et le build Docker.

## Structure

```
src/hr_assistant/
├── agent.py        # graphe LangGraph : garde-fou, agent, outils, vérification des citations
├── tools.py        # outils appelables par l'agent
├── retriever.py    # index ChromaDB
├── ingestion.py    # découpage des documents en extraits citables
├── embeddings.py   # Mistral, OpenAI ou hachage local (hors ligne)
├── guardrails.py   # anti-injection et contrôle des citations
├── hris.py         # SIRH simulé : soldes, jours ouvrés/fériés, demandes, tickets
├── notifier.py     # client webhook n8n
├── llm.py          # LLM interchangeable : Mistral, Claude, OpenAI, Groq
├── service.py      # assemblage des composants
├── api.py          # FastAPI
└── cli.py          # ingestion et chat en terminal
app/streamlit_app.py
n8n/hr_actions_workflow.json
data/docs/          # base documentaire RH (fictive)
tests/
```

## Configuration

### Changer de fournisseur / de clé API

Dans `.env`, choisissez le fournisseur et renseignez **uniquement sa clé** :

| `LLM_PROVIDER` | Clé à renseigner | Modèle par défaut | Paquet |
|---|---|---|---|
| `mistral` | `MISTRAL_API_KEY` | `mistral-large-latest` | inclus |
| `anthropic` (Claude) | `ANTHROPIC_API_KEY` | `claude-opus-5-5` | `pip install -e ".[anthropic]"` |
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` | `pip install -e ".[openai]"` |
| `groq` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` | `pip install -e ".[groq]"` |

`LLM_MODEL` permet de choisir un autre modèle du même fournisseur. Les documents sont encodés avec Mistral ou OpenAI si une de ces clés est présente, sinon avec un encodeur local hors ligne ; chaque encodeur a sa propre collection ChromaDB, réindexée automatiquement.

| Variable | Défaut | Description |
|---|---|---|
| `LLM_PROVIDER` | `mistral` | fournisseur du LLM de chat |
| `LLM_MODEL` | défaut du fournisseur | modèle de chat |
| `MISTRAL_API_KEY` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GROQ_API_KEY` | — | clé du fournisseur choisi |
| `EMBEDDINGS_PROVIDER` | `mistral` ou `openai` si clé, sinon `hashing` | encodeur des documents |
| `CHROMA_DIR` | `.chroma` | répertoire de persistance ChromaDB |
| `DOCS_DIR` | `data/docs` | documents RH à indexer |
| `N8N_WEBHOOK_URL` | — | webhook n8n des actions (vide = désactivé) |

## Pistes d'amélioration

- Authentification SSO (l'`employee_id` est aujourd'hui passé dans la requête pour la démo).
- Recherche hybride BM25 + embeddings et reranking.
- Benchmark LLM-as-judge sur un jeu de questions RH de référence.
- Connexion à un vrai SIRH et ingestion de PDF.
