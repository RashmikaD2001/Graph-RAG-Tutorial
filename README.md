# Role-Based Graph-RAG with Neo4j, LangChain, and Groq

This repository demonstrates a **Graph-RAG (Retrieval-Augmented Generation)** pipeline built with **Neo4j**, **LangChain**, and **Groq (`ChatGroq`)**, featuring **metadata-enforced role-based access control (RBAC)** at query time.

## Repository Structure

- `graph_rag.ipynb` — End-to-end Jupyter notebook covering Neo4j setup, document chunking, knowledge-graph extraction, full-text indexing, and role-based querying.
- `.env.example` — Template for required Neo4j and LLM API environment variables.

---

## Setup

1. **Create `.env`** from `.env.example`:
   ```env
   NEO4J_URI="your_neo4j_connection_string"
   NEO4J_USERNAME="your_username"
   NEO4J_PASSWORD="your_password"
   NEO4J_DATABASE="your_database"
   API_KEY="api_key_for_your_llm"
   ```

2. **Install dependencies** (first cell of `graph_rag.ipynb`):
   ```bash
   pip install --upgrade --quiet langchain langchain-community langchain-experimental langchain-groq langchain-neo4j neo4j python-dotenv
   ```

3. **Run `graph_rag.ipynb` top-to-bottom.**

---

## How Graph-RAG Works

The pipeline in `graph_rag.ipynb` runs in two phases: **Ingestion (Graph Construction)** and **Querying (Retrieval + Generation)**.

```
company_doc (text + metadata)
   │
   ▼  RecursiveCharacterTextSplitter (chunk_size=500, overlap=50)
chunks (preserve tenant_id & allowed_scopes)
   │
   ▼  LLMGraphTransformer (Person, Product | ARCHITECT, DEVELOP, MENTOR, USE)
graph_documents
   │
   ▼  graph.add_graph_documents(..., baseEntityLabel=True, include_source=True)
Neo4j Graph:
  (:Document {text, tenant_id, allowed_scopes})
       │
       ├──[:MENTIONS]──▶ (:Person / :Product :__Entity__)
       │                      │
       │                      └──[:ARCHITECT | :DEVELOP | :MENTOR | :USE]──▶ (:Person / :Product)
```

### 1. Connection & LLM Initialization
- `load_dotenv()` loads `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`, and `API_KEY`.
- `Neo4jGraph` connects to the Neo4j database.
- `ChatGroq` initializes `openai/gpt-oss-120b` (`temperature=0`, `reasoning_effort="low"`).

### 2. Document Metadata & Chunking
- Each entry in `company_doc` is wrapped in a LangChain `Document` with access metadata:
  - `tenant_id`: `"public"` or `"internal"`
  - `allowed_scopes`: `["employee", "public"]` or `["employee"]`
- `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)` splits documents into chunks while preserving every chunk's `metadata`.

### 3. Knowledge Graph Extraction
- `LLMGraphTransformer` extracts structured entities and relationships from each chunk using the schema:
  - **Nodes:** `Person`, `Product`
  - **Relationships:** `ARCHITECT`, `DEVELOP`, `MENTOR`, `USE`

### 4. Storing & Indexing in Neo4j
- `graph.add_graph_documents(graph_documents, baseEntityLabel=True, include_source=True)` writes:
  - Entity nodes (`:Person`, `:Product`, with base label `:__Entity__`) and relationships.
  - `:Document` source nodes containing `text`, `tenant_id`, and `allowed_scopes`, connected to extracted entities via `(:Document)-[:MENTIONS]->(:__Entity__)`.
- A Neo4j full-text index (`doc_text_ft`) is created on `:Document(text)` so relevant chunks can be searched directly in Neo4j without a separate embedding model:
  ```cypher
  CREATE FULLTEXT INDEX doc_text_ft IF NOT EXISTS
  FOR (d:Document) ON EACH [d.text]
  ```

---

## How Role-Based Querying Is Implemented

### Why not `GraphCypherQAChain`?
`GraphCypherQAChain` lets the LLM write arbitrary Cypher queries from the schema and user question. Passing `"role"` to `chain.invoke(...)` does not enforce access control—and relying on an LLM prompt to remember `WHERE $role IN d.allowed_scopes` is unsafe against omitted filters or prompt injection.

### The `ask_with_role(query, role, top_k=5)` Pipeline
Access control is enforced **in parameterized Cypher inside Neo4j before the LLM sees any data**:

1. **Sanitize the search string (`_to_lucene_query`):**
   Extracts alphanumeric tokens (`[A-Za-z0-9_]+`) and joins them with `OR` so characters like `+` (e.g., `CambioQ+`) or `?` do not trigger Lucene query syntax errors.

2. **Pre-filter `:Document` chunks by `$role`:**
   ```cypher
   CALL db.index.fulltext.queryNodes("doc_text_ft", $search_query) YIELD node AS d, score
   WHERE $role IN d.allowed_scopes
   ```
   Only `:Document` nodes whose `allowed_scopes` list includes `$role` are retrieved.

3. **Prevent graph-traversal leakage across entities:**
   Entities (such as `Cambio` or `Shehan`) can appear in both `public` and `internal` chunks. When expanding 1-hop relationships from `d` via `[:MENTIONS]`, neighbors are included **only if** they are also grounded in an authorized `:Document`:
   ```cypher
   [
     (d)-[:MENTIONS]->(e:__Entity__)-[r]->(neighbor:__Entity__)
     WHERE EXISTS {
         MATCH (neighbor)<-[:MENTIONS]-(nd:Document)
         WHERE $role IN nd.allowed_scopes
     }
     | e.id + " -[" + type(r) + "]-> " + neighbor.id
   ] AS graph_facts
   ```

4. **Authorized fallback:**
   If keyword search returns no rows, `ask_with_role` falls back to:
   ```cypher
   MATCH (d:Document)
   WHERE $role IN d.allowed_scopes
   ```
   If still empty (for example, an unauthorized or unknown role), it immediately returns `"I do not have access to any information to answer this question."` without calling the LLM.

5. **Grounded answer generation:**
   Only the authorized chunk text and `graph_facts` are formatted into `ROLE_PROMPT`, instructing `llm` to answer strictly from the provided authorized context.

---

## Example Usage

```python
# Public user asking a public question -> Allowed
response = ask_with_role(
    query="How many employees are there in Cambio Sri Lanka?",
    role="public"
)
print(response["result"])

# Public user asking an internal question -> Restricted
response = ask_with_role(
    query="What is CambioQ+ and what technology stack does Cambio use?",
    role="public"
)
print(response["result"])

# Employee asking an internal question -> Allowed
response = ask_with_role(
    query="What is CambioQ+ and what technology stack does CambioQ+ use?",
    role="employee"
)
print(response["result"])
```
