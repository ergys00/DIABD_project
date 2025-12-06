# DIABD - Enron Email RAG Pipeline
## Sistema Distribuito di Retrieval-Augmented Generation (RAG) per Email Aziendali con HDFS, Spark, Redis e LLM
### Progetto DATA INTENSIVE APPLICATION AND BIG DATA

## Introduzione
Questo progetto ha l'obiettivo di costruire una pipeline distribuita per l'analisi e l'interrogazione intelligente di archivi di email aziendali. Il sistema implementa un'architettura **RAG (Retrieval-Augmented Generation)** completa che parte dall'ingestione di dati (dataset Enron) in un file system distribuito, passa per l'elaborazione parallela tramite Spark, fino all'indicizzazione vettoriale e alla generazione di risposte tramite LLM (Large Language Model). L'intera infrastruttura è containerizzata tramite **Docker** e orchestrata con **Docker Compose**, integrando servizi per lo storage distribuito, il calcolo parallelo e la ricerca semantica.

![alt text](scheme.png)

## Architettura del Sistema
Il flusso dei dati segue la seguente pipeline:

`emails.csv` → **HDFS** → **Spark** → **Redis Vector DB** → **RAG App (Gradio/LLM)**

I componenti principali sono:

1. **Data Lake (Hadoop HDFS):** Archiviazione distribuita del dataset.
2. **Preprocessing & ETL (Apache Spark):** Pulizia, estrazione metadati e chunking del testo.
3. **Vector Database (Redis Stack):** Memorizzazione degli embedding e ricerca semantica.
4. **RAG Application:** Interfaccia utente Gradio e logica di integrazione con il modello LLM.

## Dataset
Il dataset utilizzato per questo progetto è una versione del **Enron Email Dataset**, contenente email scambiate dai dipendenti della Enron Corporation. Il file denominato `emails.csv` contiene i dati delle comunicazioni aziendali. Ogni elemento del dataset rappresenta una singola email e include:

- `file`: il percorso del file originale;
- `message`: il contenuto completo dell'email, che include header (mittente, destinatario, data, oggetto) e il corpo del testo non strutturato.

Il dataset viene inizialmente **caricato all'interno di HDFS** (Hadoop Distributed File System) tramite il container `namenode`, per garantire la persistenza e la disponibilità dei dati al cluster di elaborazione distribuita.

## Preprocessing e Parsing tramite Apache Spark
Il dataset presente su HDFS viene elaborato tramite una pipeline **ETL** (Extract, Transform, Load) realizzata con **Apache Spark**. Dato che i messaggi non sono strutturati, lo script `hadoop_spark.py` si occupa di:

- **Parsing**: Utilizzo di espressioni regolari per estrarre campi strutturati come `sender` (Mittente) e `subject` (Oggetto) dal corpo del messaggio;
- **Filtering**: Selezione delle email rilevanti, filtrando per dominio aziendale (es. `@enron.com`) e rimuovendo messaggi troppo brevi o privi di contenuto significativo;
- **Chunking e Preparazione RAG**: Creazione di una colonna `rag_text` che concatena mittente, oggetto e contenuto, troncata a 4000 caratteri per la successiva fase di embedding. A ogni segmento viene assegnato un `chunk_id` univoco.

Il risultato di questa fase viene salvato in formato **Parquet** in una directory condivisa, pronto per l'ingestion nel database vettoriale.

## Calcolo degli Embedding con SentenceTransformers
Una volta processati i dati da Spark, il sistema avvia la fase di generazione degli **embedding vettoriali**. Per il calcolo degli embedding, viene utilizzato il modello `msmarco-distilbert-base-v4` della libreria **SentenceTransformers**. Questo modello è stato addestrato per task di *Semantic Search*, permettendo di rappresentare email con contenuti simili tramite vettori vicini nello spazio multidimensionale.

## Indicizzazione in Redis (Vector Database)
I vettori generati, insieme ai metadati associati (mittente, oggetto, testo originale), vengono caricati all'interno di **Redis Stack**, utilizzato come **Vector Database**. Redis è stato configurato per creare un indice (`idx:emails_vss`) che supporta la ricerca vettoriale. Questo permette di eseguire query di similarità (KNN - K-Nearest Neighbors) basate sulla distanza del coseno, necessarie per recuperare le email più pertinenti rispetto alla domanda dell'utente.

## Generazione delle Risposte (RAG) con Qwen e LangChain
Il sistema implementa un'applicazione Python che orchestra il flusso **RAG (Retrieval-Augmented Generation)**:

1. **Retrieval**: Quando l'utente inserisce una domanda in linguaggio naturale tramite l'interfaccia web, il sistema calcola l'embedding della query e interroga Redis per recuperare i "chunk" di email più rilevanti.
2. **Generation**: I contenuti recuperati vengono forniti come contesto al **Large Language Model (LLM)**. In questo progetto viene utilizzato **Qwen 2.5-7B-Instruct** (tramite endpoint HuggingFace), un modello che sintetizza le informazioni trovate e genera una risposta contestualizzata.
3. **Interfaccia**: Il sistema è accessibile tramite una UI interattiva sviluppata con **Gradio**, che permette di dialogare con l'applicazione in tempo reale.
## Fasi del Progetto

### FASE 1 – Ingestione Dati su HDFS
Il container `namenode` gestisce il file system distribuito HDFS. Tramite script automatizzati, il dataset `emails.csv` viene caricato dalla cartella locale `/input_data` al percorso HDFS `/user/root/input/`. Questo garantisce che i dati siano accessibili in modo distribuito al cluster di calcolo.

La configurazione di HDFS è definita nel file `hadoop.env`:
- `CORE_CONF_fs_defaultFS=hdfs://namenode:9000`: specifica l'endpoint del namenode come file system di default sulla porta 9000;
- `HDFS_CONF_dfs_replication=3`: imposta il fattore di replica a 3, garantendo ridondanza e tolleranza ai guasti attraverso la duplicazione dei blocchi su più datanode;

### FASE 2 – Preprocessing Distribuito con Apache Spark
Un cluster Spark (Master + Worker) esegue il preprocessing dei dati. Lo script `hadoop_spark.py`:
- Legge il file CSV direttamente da HDFS (`hdfs://namenode:9000/...`).
- Utilizza espressioni regolari per parsare i messaggi e separare i metadati.
- Filtra le email pertinenti (es. dominio `@enron.com` e lunghezza minima).
- Genera "chunk" di testo ottimizzati per il RAG e salva l'output in formato **Parquet** su un volume condiviso.

### FASE 3 – Indicizzazione e Embedding (Redis)
L'applicazione RAG (`rag.py`) monitora la disponibilità dei dati processati. Una volta rilevati:
- Vengono generati gli embedding vettoriali per ogni chunk utilizzando il modello **SentenceTransformer** (`msmarco-distilbert-base-v4`).
- I dati vengono caricati in **Redis Vector DB**.
- Viene creato un indice `idx:emails_vss` che supporta ricerche vettoriali basate su distanza del coseno (`COSINE`) e ricerche full-text sui metadati.

### FASE 4 – Retrieval-Augmented Generation & User Interface
L'applicazione espone un'interfaccia web basata su **Gradio**.
Quando l'utente pone una domanda:
1.  **Retrieval:** La query viene convertita in vettore e confrontata con i documenti in Redis per trovare le email più semanticamente vicine.
2.  **Augmentation:** I contenuti recuperati vengono forniti come contesto all'agente intelligente.
3.  **Generation:** L'agente, basato su LangChain e alimentato dal modello **Qwen 2.5** (tramite HuggingFace Endpoint), genera una risposta puntuale basata sulle email trovate.


## Guida all'Installazione ed Esecuzione

### Prerequisiti
- Docker Desktop installato e attivo.
- Connessione internet (per il pull delle immagini e l'accesso alle API HuggingFace).
- Un file `emails.csv` posizionato nella cartella `data/` (o nel percorso montato come volume).

### Avvio della Pipeline (Windows)
È stato predisposto uno script batch `run_docker_hadoop_spark.bat` che automatizza l'intero processo. Eseguendolo, avverranno i seguenti passaggi:

1.  **Build & Start:** Avvio dei container definiti nel `docker-compose.yml` (Hadoop, Spark, Redis, RAG App).
2.  **HDFS Setup:** Creazione delle directory in HDFS e upload del file `emails.csv`.
3.  **Spark Processing:** Sottomissione automatica del job `hadoop_spark.py` al master Spark.
4.  **RAG Start:** Avvio dello script Python che indicizza i dati in Redis e lancia l'interfaccia web.

Comando manuale per avviare lo script:
```bash
.\run_docker_hadoop_spark.bat
