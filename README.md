# AI-Powered College Placement Preparation Assistant

A prompt-engineered GenAI web app for resume-aware interview practice. A student uploads a
resume PDF and picks a target role; the app builds a structured profile, retrieves relevant
questions and preparation material from a curated knowledge base (RAG), runs a text-based
mock interview, scores every answer against an explicit rubric, and produces a personalised
preparation report with a 7-day practice plan.

*Mini project - B.Tech CSE (AI & ML), Prompt Engineering and Optimization for Generative AI (UE24AM343AB5).*

```
Resume PDF -> profile.json -> role + profile + retrieved context -> questions[] -> answers[] -> evaluation.json -> final report
```

| Review 1 objective | Where it is implemented |
|---|---|
| Build a structured student profile | `placement_assistant/resume/` - PyMuPDF text, anonymised LLM extraction validated against the resume, rule-based parser + skill lexicon |
| Retrieve role-relevant material (RAG) | `placement_assistant/rag/` - 112-record curated knowledge base, BM25 / dense / hybrid retrieval, multi-query with role boost |
| Run and evaluate an interview | `placement_assistant/interview/` - grounded question generation, single interview sequence, rubric scoring with JSON validation |
| Personalise next steps | `placement_assistant/report/` - readiness score, strengths/gaps, skill coverage, recommendations mapped to the KB, 7-day plan |
| Prompt evaluation | `placement_assistant/experiments/` + Prompt Lab page - baseline vs structured prompts on a fixed test set |

---

## Quick start

Requires Python 3.10+ (64-bit; tested on 3.12). Full step-by-step instructions with screenshots:
[docs/How_To_Run_Guide.pdf](docs/How_To_Run_Guide.pdf).

**Windows - two files do everything** (double-click them, or type them in the VS Code terminal):

```bash
.\setup.bat
```

```bash
.\run_app.bat
```

`setup.bat` finds Python, creates `.venv` (or rebuilds it if it is broken or was created in another
folder), installs `requirements.txt` with retries, checks the imports, prepares the sample resume and
runs the 85 tests. It is safe to re-run, explains any failure in plain English (network, OneDrive file
locks, long paths, wrong Python) and keeps the full pip log in `outputs/setup_log.txt`.
`run_app.bat` starts the app with the project's own Python - no activation needed.
VS Code picks up `.venv` from `.vscode/settings.json`; the Run and Debug panel has entries for the app,
the tests and the key setup.

**macOS / Linux (or manual setup)** - run one command at a time:

```bash
python3 scripts/setup_env.py
```

or, by hand: `python -m venv .venv`, activate it (`.venv\Scripts\Activate.ps1` / `source .venv/bin/activate`),
`python -m pip install -r requirements.txt`, then `python -m streamlit run app.py`.

Open http://localhost:8501, click **Use sample resume**, and follow steps 1-4 in the sidebar.
Every script checks that it runs with the project's Python and, if not, prints the exact command to use
instead of a `ModuleNotFoundError` traceback.

### Enable Gemini (recommended)

The app works fully **offline** (rule-based fallbacks for every module). For LLM features,
create a key in Google AI Studio, then run:

```bash
.venv\Scripts\python.exe scripts\set_gemini_key.py
```

It asks for the key with hidden input (Gemini keys start with `AIza` and are 39 characters), strips
paste mistakes such as quotes or a `GEMINI_API_KEY=` prefix, **checks the key with Google before
saving it** (so a wrong paste never overwrites a working key), saves it to the git-ignored `.env` and
makes a test call. Restart the app; the sidebar shows "Gemini connected". At start-up the app checks the
key with one free metadata call: if Google rejects it, the sidebar says so in red and the app runs
offline instead of failing on every step. `python scripts/live_check.py` runs one full session against
Gemini and records what happened.

| Mode | Profile | Retrieval embeddings | Questions | Evaluation | Report summary |
|---|---|---|---|---|---|
| Gemini (gemini-3.5-flash + gemini-embedding-001) | LLM extraction (anonymised, validated) | Gemini embeddings (cached) | LLM, grounded in retrieved ids | Structured rubric prompt + JSON | LLM narrative from computed numbers |
| Offline | Rule-based parser | TF-IDF char n-grams | Directly from KB + project template | Rule-based estimate | Rule-based summary |

### Windows note: long paths

If the project lives in a very deep folder, `pip` can fail with a path-length error; `setup.bat`
detects this and tells you to move the project to a short path such as `C:\projects\placement-assistant`.

---

## Using the app

1. **Profile** - upload a text-based PDF (or paste text), choose a role (or type a custom one and optionally paste a job description). Review the extracted profile, fix the skill list, and see your skill coverage for the role.
2. **Questions** - choose the number of questions and retrieval mode, then generate. The *Retrieved context* tab shows exactly which knowledge-base records were retrieved, by which query, with scores. "Avoid questions from my earlier sessions" gives new questions on repeat practice.
3. **Interview** - answer one question at a time. After each answer you see rubric scores, strengths, improvements, missed points, a model-answer outline and a likely follow-up.
4. **Report** - readiness score, rubric and topic charts, strengths/gaps, skill coverage, recommendations with KB resources, a 7-day plan, and exports (`report.md`, `report.json`, `evaluation.json`, or "Save all to outputs/").
5. **Prompt Lab** - run the prompt comparison, view every prompt template rendered with sample data, rate outputs manually (1-5) and export results.
6. **Knowledge Base** - compare BM25, dense and hybrid retrieval side by side; browse and filter records; see coverage per role.

Command-line alternatives:

```bash
python scripts/cli_demo.py --role "Data Analyst" --auto
```

```bash
python scripts/run_prompt_comparison.py --repeats 3
```

```bash
python scripts/validate_kb.py
```

```bash
python scripts/evaluate_retrieval.py
```

Record the captioned demo video (needs `pip install playwright`; it uses your installed Edge or
Chrome, then `python -m playwright install chromium ffmpeg` if neither is available):

```bash
python scripts/record_demo.py
```

### Project deliverables

| Deliverable | Location |
|---|---|
| Working Streamlit app | `app.py` (this repository) |
| Curated question/resource dataset | `data/knowledge_base/` (112 records) |
| 20-paper literature survey | `docs/Literature_Survey.docx` (+ PDF) |
| Project report | `docs/Team-5-Project-Report.docx` (+ PDF) |
| IEEE-format paper | `docs/Team-5-IEEE-Report.pdf` (+ DOCX) |
| Final review presentation (29 slides) | `docs/Team-5-Final-Review-Presentation.pdf` |
| Demo | `docs/demo/placement_assistant_demo.webm`, `docs/demo/DEMO_SCRIPT.md`, screenshots in `docs/demo/screens/` |
| Prompt comparison and retrieval results | `outputs/experiments/` (created by the scripts above) |

---

## Project structure

```
placement-assistant/
├── setup.bat, run_app.bat         One-step setup and app launcher (Windows)
├── requirements.txt               Library ranges (requirements-lock.txt: exact versions last verified)
├── .vscode/                       Use .venv in VS Code; Run and Debug entries
├── app.py                         Streamlit entry point (sidebar, navigation)
├── ui/                            One module per page + shared widgets/state
├── placement_assistant/
│   ├── config.py                  Settings from environment / .env
│   ├── deps.py                    Friendly 'wrong Python / missing packages' check
│   ├── schemas.py                 Pydantic data contracts shared by all modules
│   ├── prompts.py                 All prompt templates (versioned, documented)
│   ├── pipeline.py                End-to-end facade used by UI, CLI and tests
│   ├── roles.py                   Target roles, free-text role resolution, skill coverage
│   ├── text.py                    Tokeniser/stemmer shared by BM25 and scoring
│   ├── llm/                       Gemini client, provider interface, JSON validation + repair
│   ├── resume/      (Task 1)      PDF text, profile extraction, redaction, skill lexicon
│   ├── rag/         (Task 2)      Knowledge base, BM25, embeddings, vector store, retriever
│   ├── interview/   (Task 3)      Question generation, evaluator (rubric), session state
│   ├── report/      (Task 4)      Report builder, Markdown/JSON export
│   └── experiments/ (Task 4)      Prompt comparison study
├── data/
│   ├── knowledge_base/*.json      Curated question bank (6 domain files, 112 records)
│   ├── roles.json                 8 target roles with required skills and core topics
│   ├── test_sets/answer_eval_set.json   Fixed test set for the prompt study
│   └── samples/                   Fictional sample resume (PDF + text)
├── docs/                          Literature survey, project report, demo video/script, sample contracts
├── scripts/                       Setup, CLI demo, prompt study, retrieval eval, live check, demo recorder, key setup
└── tests/                         85 pytest tests (unit, integration, Gemini client, Streamlit UI)
```

### Team ownership (Review 1 allocation)

| Task | Code | Tests | Output contract |
|---|---|---|---|
| 1. Resume Analysis & Student Profiling | `resume/`, `roles.py` | `tests/test_resume.py` | `profile.json` (`StudentProfile`) |
| 2. RAG & Interview Question Retrieval | `rag/`, `interview/questions.py`, `data/knowledge_base/` | `tests/test_retrieval.py` | `questions.json` + retrieved context |
| 3. Mock Interview & Answer Evaluation | `interview/evaluator.py`, `interview/session.py` | `tests/test_interview.py` | `evaluation.json` (`AnswerEvaluation`) |
| 4. Reporting, Personalization & Prompt Evaluation | `report/`, `experiments/`, `ui/`, `app.py` | `tests/test_end_to_end.py`, `tests/test_app_ui.py` | Streamlit app + `report.md` |

Each module can be run and tested on its own; `docs/sample_contracts/` holds example JSON for
every hand-off, and `schemas.py` is the single source of truth for field names.

---

## How it works

### 1. Resume analysis (Task 1)

- **Text extraction** - PyMuPDF (`get_text(sort=True)`), ligature/bullet normalisation, re-joining of lines the PDF layout wrapped. Scanned PDFs without a text layer are rejected with a clear message (OCR is out of scope).
- **Rule-based parser** - section-heading detection, regexes for education/years/CGPA/durations, project and experience segmentation, and a ~100-skill lexicon with aliases (`reactjs` -> React, `sklearn` -> scikit-learn). Token-boundary matching avoids `Java` inside `JavaScript`; ambiguous names (C, R, Go) are only accepted inside a Skills section.
- **LLM extraction** - the resume is **anonymised first** (name, email, phone, links and personal-detail lines such as date of birth or gender are removed), sent with a fixed JSON schema, validated with Pydantic, and then **checked against the resume text**: skills the resume never mentions are dropped and listed in a warning; empty sections are back-filled from the rule-based parser. Contact details stay local and are never written to `profile.json`.

### 2. Retrieval-augmented question generation (Task 2)

- **Knowledge-base record** (Review 1 format): `id, question, topic, skills[], roles[], difficulty, category, answer, key_points[], resource, source, source_url`. 112 original records across DSA, OOP, DBMS/SQL, OS, networks, Python/Java/JavaScript/React, APIs, system design, security, testing, ML/DL/GenAI, statistics, data analysis, DevOps/cloud, behavioral and HR.
- **Indexing** - question + topic/skill tags (up-weighted, a simple BM25F-style field weighting) + short answer + key points. Role tags are metadata, not text.
- **Retrieval modes** - `bm25` (Okapi BM25, own implementation), `dense` (Gemini embeddings online, character n-gram TF-IDF offline, optional Sentence-BERT), `hybrid` (Reciprocal Rank Fusion). Exact inner-product search with FAISS when installed, NumPy otherwise. Records tagged for the target role get a soft boost.
- **Multi-query construction** - role core topics, the student's project technologies and listed skills, and *gap* queries for role skills missing from the resume are interleaved; results are merged round-robin with at most two records per topic so no single query dominates.
- **Generation** - the prompt receives the anonymised profile, role focus areas, optional job description and the retrieved records with ids. Output is validated: unknown `source_ids` are removed (citation check), duplicates dropped, missing expected points back-filled from the cited record, and any shortfall filled from the KB. Offline, questions come directly from the retrieved records plus a project question built from the resume.

### 3. Interview and evaluation (Task 3)

Rubric (integer 1-5 each, with written anchors in the prompt):

| Criterion | Weight | What it measures |
|---|---|---|
| Correctness | 0.35 | Factually right; covers the expected points |
| Relevance | 0.25 | Answers what was asked |
| Clarity | 0.20 | Structured, concise, easy to follow |
| Technical depth | 0.20 | How/why, trade-offs, examples, complexity; for behavioral/project questions, STAR evidence |

The **overall score is computed in code** from the four criteria (never taken from the model),
and mapped to 0-100 % for the readiness score. The structured prompt separates question, expected
points, retrieved reference notes and the delimited answer, gives a procedure (compare with expected
points, check errors, score each criterion independently, do not reward length) and one format
example. Invalid JSON triggers one repair retry with the validator's error, then the rule-based
estimate is shown with a note.

### 4. Report and personalisation (Task 4)

Readiness = mean percentage over all questions (skipped = 0 %). Strengths and weaknesses come from
topic and criterion averages; recommendations follow explicit rules (weak topics first, then
questions not attempted, then role skills missing from the resume, then answer-craft tips) and are
mapped to unused knowledge-base resources. The 7-day plan schedules one focus area per day and ends
with project/STAR preparation and a fresh mock interview. With Gemini, an extra prompt only rewrites
the computed facts into a short narrative.

---

## Prompt engineering

All templates live in `placement_assistant/prompts.py` and can be viewed rendered in the Prompt Lab.

| Template | Techniques |
|---|---|
| `profile_extraction` | role prompting, explicit extraction rules, anonymised + delimited input, fixed JSON schema, no-inference rule for sensitive attributes |
| `question_generation` | role prompting, RAG context with citable ids, question-mix constraints, difficulty ordering, fixed JSON schema |
| `evaluation_baseline` | the one-line reference prompt: "Evaluate this interview answer." |
| `evaluation_structured` | role + context + rubric anchors + procedure + bias controls + one-shot format example + fixed JSON keys |
| `report_narrative` | grounding on computed numbers, advisory-language constraint, fixed JSON schema |

### Prompt comparison study

Variants run on the same 12 answers in `data/test_sets/answer_eval_set.json` (good / partial / poor
answers, including one prompt-injection attempt):

- `baseline` - "Evaluate this interview answer."
- `structured_prompt_only` - structured prompt, plain text mode
- `structured_json_mode` - structured prompt with Gemini JSON mode (what the app uses)
- `heuristic` - rule-based scorer (offline reference, not an LLM)

Metrics: strict and lenient **JSON validity**, **required-field completeness** (10 fields),
**average latency**, share of outputs with an extractable score, **MAE and Spearman correlation
against the reference labels**, score **standard deviation across repeats** (consistency), and a
**manual relevance rating (1-5)** entered in the Prompt Lab or in the exported CSV.

Report what you observe. The reference labels are author-assigned and should be spot-checked; with
12 items, differences are indicative, not statistically conclusive.

Measured results (November 2026; LLM variants on `gemini-3.1-flash-lite`, one run each):

| Variant | Answered | Valid JSON | Required fields | Spearman vs reference | MAE |
|---|---|---|---|---|---|
| Baseline prompt | 10/12 | 0% | 0% | 0.12 | 0.80 |
| Structured (text mode) | 6/12 | 100% | 100% | 0.93 | 0.59 |
| Structured + JSON mode | 8/12 | 100% | 100% | 0.93 | 0.41 |
| Rule-based scorer (offline) | 12/12 | 100% | 100% | 0.88 | 0.56 |

12 of the 36 LLM requests failed at the API (free-tier 503 "high demand" and timeouts) and are
counted separately rather than as invalid output. Retrieval on 20 paraphrased probe queries
(`scripts/evaluate_retrieval.py`): hit@1 BM25 0.80, Gemini dense 1.00, hybrid 0.90.

---

## Testing

```bash
pytest
```

85 tests, about 10 seconds, no network or API key needed (a scripted fake LLM exercises the LLM paths):

- **Schemas and JSON** - coercion, clamping, extraction from fenced/prose output, repair retry, provider-error handling.
- **Resume** - PDF extraction (generated PDF), rejection of empty/corrupt/scanned files, rule-based profile fields, lexicon boundaries, wrapped-line merging, PII redaction, LLM profile validated against the resume (hallucinated skill dropped, no PII in the prompt), fallback on invalid output.
- **Retrieval** - KB validity and role coverage, BM25 ranking, each of 5 probe queries found by every mode, filters and exclusions, role boost, FAISS = NumPy ranking, query construction, bundle diversity, role resolution, skill coverage.
- **Interview** - question mix, ordering, distinct topics, citation validation of LLM questions, fallbacks, rubric ordering of good/partial/poor answers, overall computed in code, prompt-injection delimiting, session state.
- **End-to-end** - all five contract files written (and `profile.json` has no contact data), recommendations for weak and unattempted topics, fake-LLM full pipeline, comparison harness metrics, settings from environment.
- **Gemini client** - retired-model fallback, timeout/overload fallback, daily-quota fallback, rate-limit wait, unsupported thinking setting.
- **UI** - every Streamlit page renders, and a full click-through: sample resume -> questions -> interview (all answers) -> report.

---

## Configuration

Set in the environment or `.env` (see `.env.example`).

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | - | Enables LLM features |
| `GEMINI_MODEL` | `gemini-3.5-flash` | Generation model; if Google retires it or it times out, the client switches to the next available model (gemini-3.1-flash-lite, gemini-3.6-flash, ...) |
| `GEMINI_EMBEDDING_MODEL` / `EMBEDDING_DIM` | `gemini-embedding-001` / 768 | Embeddings |
| `GEMINI_THINKING_LEVEL` | `minimal` | Gemini 3 thinking level; `minimal` is fastest and avoided free-tier timeouts in our runs |
| `GEMINI_THINKING_BUDGET` | model default | Gemini 2.5 models only; `0` disables thinking |
| `EMBEDDING_BACKEND` | `auto` | `auto`, `gemini`, `sbert` (needs `sentence-transformers`), `tfidf` |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid`, `bm25`, `dense` |
| `NUM_QUESTIONS` | 6 | Default interview length |
| `REDACT_PII` | `true` | Anonymise resume text before LLM calls |
| `MAX_JSON_RETRIES` | 1 | Repair attempts for invalid JSON |
| `LLM_TIMEOUT_S` | 45 | Request timeout (rate-limit 429s wait for the suggested cooldown and retry) |

### Adding knowledge-base records

Add objects to any file in `data/knowledge_base/` (or a new `*.json` file with
`{"domain": ..., "records": [...]}`), using a unique id such as `DSA-017` and role ids from
`data/roles.json` (or `general`). Then run `python scripts/validate_kb.py`. Gemini embeddings are
cached in `.cache/` and rebuilt automatically when the knowledge base changes.

---

## Guardrails and responsible use

- API keys come only from the environment; nothing secret is written to outputs.
- The LLM never receives the student's name, contact details or personal-detail lines, and is instructed not to infer sensitive attributes (motivated by bias findings in LLM resume screening).
- Every LLM output is schema-validated; numbers that matter (overall, readiness) are computed in code.
- Candidate answers are delimited and treated as data, so instructions inside an answer are ignored.
- Scores are labelled as practice feedback, not hiring decisions, throughout the UI and exports.

## Known limitations

- Quality depends on resume formatting and on LLM behaviour; unusual layouts may need the "edit skills" step.
- The knowledge base (112 records) and the prompt test set (12 answers) are small.
- Offline scores are keyword/structure estimates: they cannot judge reasoning the way an LLM or a mentor can.
- LLM judges can show verbosity or position bias; spot-check important feedback manually.
- Out of scope for the MVP (as proposed in Review 1): voice/video analysis, fine-tuning, multi-agent workflows, production deployment.
