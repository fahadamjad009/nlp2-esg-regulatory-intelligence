\# 🌿 NLP2 — ESG \& Regulatory Document Intelligence



> Upload any ESG report or regulatory filing — instantly extract \*\*named entities\*\*, \*\*ESG topics\*\*, \*\*semantic similarity\*\*, \*\*composite ESG score\*\*, \*\*word cloud\*\*, and \*\*extractive summary\*\* — powered by spaCy, Sentence Transformers, and Plotly.



!\[Python](https://img.shields.io/badge/python-3.11-3776AB?style=flat\&logo=python\&logoColor=white)

!\[spaCy](https://img.shields.io/badge/spaCy-3.8-09A3D5?style=flat\&logo=spacy\&logoColor=white)

!\[HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=flat\&logo=huggingface\&logoColor=black)

!\[Streamlit](https://img.shields.io/badge/Streamlit-1.58-FF4B4B?style=flat\&logo=streamlit\&logoColor=white)

!\[Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75?style=flat\&logo=plotly\&logoColor=white)

!\[License](https://img.shields.io/badge/license-MIT-green)



\### \[▶ View Live App on Streamlit Cloud](https://nlp2-esg-regulatory-intelligence.streamlit.app)



\---



\## Why this project



Most ESG analytics tools are proprietary black boxes. This project builds an open, end-to-end NLP pipeline for ESG and regulatory document analysis — PDF ingestion, spaCy NER, sentence-transformer topic modelling, cosine similarity heatmaps, keyword-based extractive summarisation, and a composite ESG scoring engine — all surfaced through a 6-tab interactive Streamlit dashboard. Upload any real ESG report and get instant intelligence.



\*\*Target use case:\*\* ESG analysts, regulatory compliance teams, sustainable finance, TCFD/ISSB disclosure review, law firms processing regulatory filings.



\---



\## Live Demo



Six-tab interactive dashboard — upload any PDF or use the built-in sample (synthetic BHP ESG Report 2023):



| Tab | What it shows |

|---|---|

| \*\*📊 Overview \& ESG Score\*\* | 5 key metrics · ESG composite gauge (0–100) · ESG category donut · Sentence importance vs topic confidence scatter |

| \*\*☁️ Word Cloud\*\* | Interactive word cloud filterable by topic and ESG category · Top 20 terms bar chart |

| \*\*🔍 Named Entities\*\* | 56 entities across 5 types · Filter by type · Entity type distribution bar + pie · Per-type horizontal bars · Co-occurrence network |

| \*\*🗂️ Topics \& Treemap\*\* | 6 ESG topics · Sentence count + confidence bars · Interactive treemap (ESG category → topic hierarchy) · Per-topic summaries |

| \*\*🧠 Semantic Similarity\*\* | Cosine similarity heatmap across sentences · Slider controls · Most similar sentence pairs table |

| \*\*📝 Summary\*\* | Top sentences by importance score · Colour-coded by topic · Importance score bar chart · Full summary text export |



\---



\## All components



| Component | File | What it does |

|---|---|---|

| PDF extraction | `src/pdf\_extractor.py` | pdfplumber page extraction, sentence splitting, text cleaning |

| NER pipeline | `src/ner\_pipeline.py` | spaCy NER (ORG, MONEY, PERCENT, DATE, GPE, LAW) + ESG keyword classification |

| Topic modeller | `src/topic\_modeller.py` | Sentence-transformer embeddings + cosine similarity to 6 ESG topic descriptions |

| Summariser | `src/summariser.py` | Extractive scoring by keyword density + position weighting, per-topic summaries |

| Dashboard | `app.py` | 6-tab Streamlit app — gauge, word cloud, NER network, treemap, heatmap, summary |



\---



\## NLP skills demonstrated



| Skill | Where | Interview talking point |

|---|---|---|

| \*\*Named Entity Recognition\*\* | `ner\_pipeline.py` — spaCy `en\_core\_web\_sm` | "spaCy's NER uses CNN + transition-based parsing — 60k tokens/sec on CPU" |

| \*\*Sentence embeddings\*\* | `topic\_modeller.py` — `all-MiniLM-L6-v2` | "MiniLM produces 384-dim embeddings — 5× faster than BERT with 99% quality" |

| \*\*Cosine similarity\*\* | Topic assignment + heatmap | "Semantic similarity without fine-tuning — zero-shot topic classification" |

| \*\*ESG keyword classification\*\* | `ner\_pipeline.py` | "Rule-based fallback complements embedding similarity for domain terms" |

| \*\*Extractive summarisation\*\* | `summariser.py` | "Keyword density × position weighting — interpretable alternative to abstractive models" |

| \*\*Co-occurrence network\*\* | `app.py` | "Entity graph — nodes = entities, edges = same-sentence co-occurrence" |

| \*\*Interactive heatmap\*\* | Tab 5 — Plotly | "Cosine similarity matrix visualised as a heatmap — reveals semantic clusters" |

| \*\*ESG composite scoring\*\* | Tab 1 — gauge | "Weighted E/S/G sentence distribution → normalised 0–100 score" |

| \*\*PDF ingestion\*\* | `pdf\_extractor.py` — pdfplumber | "pdfplumber handles multi-column layouts and table extraction — more robust than PyPDF2" |

| \*\*Topic treemap\*\* | Tab 4 — Plotly treemap | "Hierarchical ESG category → topic decomposition — Plotly px.treemap with drill-down" |



\---



\## Dataset / Sample Document



Synthetic BHP Group ESG Report 2023 — generated locally with `reportlab`. Contains realistic:



| Section | Content |

|---|---|

| Environmental | Net zero targets, Scope 1/2 emissions, renewable energy, water, biodiversity |

| Social | Gender diversity, indigenous employment, safety, human rights, supply chain |

| Governance | Board structure, TCFD disclosure, audit committee, remuneration, compliance |

| Regulatory | NGER Act 2007, Modern Slavery Act 2018, ISSB framework, ASX CGP, Basel III |

| Targets | 2030/2050 commitments, USD investment figures, percentage targets |



Any real ESG PDF can be uploaded via the sidebar — the pipeline is document-agnostic.



\---



\## Project structure

nlp2-esg-regulatory-intelligence/

├── app.py                        6-tab Streamlit dashboard

├── src/

│   ├── pdf\_extractor.py          PDF → sentences pipeline (pdfplumber)

│   ├── ner\_pipeline.py           spaCy NER + ESG keyword classification

│   ├── topic\_modeller.py         Sentence-transformer topic assignment

│   └── summariser.py             Extractive summarisation + topic summaries

├── data/

│   ├── sample\_esg.pdf            Synthetic ESG report (reportlab)

│   ├── extracted\_sentences.csv   PDF → sentence output

│   ├── sentences\_with\_esg.csv    + ESG category labels

│   ├── sentences\_with\_topics.csv + topic assignments + confidence

│   ├── entities.csv              All NER entities with context

│   ├── topic\_summary.csv         Topic distribution summary

│   └── summary\_sentences.csv     Top-scored summary sentences

├── .streamlit/

│   └── config.toml               Dark green theme

├── requirements.txt

├── packages.txt

└── .gitignore



\---



\## Local setup



```bash

git clone https://github.com/fahadamjad009/nlp2-esg-regulatory-intelligence.git

cd nlp2-esg-regulatory-intelligence

python -m venv venv

venv\\Scripts\\activate        # Windows

pip install -r requirements.txt

python -m spacy download en\_core\_web\_sm

```



\*\*Generate sample document + run pipeline:\*\*

```bash

python src/pdf\_extractor.py

python src/ner\_pipeline.py

python src/topic\_modeller.py

python src/summariser.py

```



\*\*Run the app:\*\*

```bash

streamlit run app.py

```



\---



\## Tech stack



Python · spaCy · Sentence Transformers · HuggingFace · BERTopic · pdfplumber · reportlab · Streamlit · Plotly · WordCloud · scikit-learn



\---



\## License



MIT — see `LICENSE`

