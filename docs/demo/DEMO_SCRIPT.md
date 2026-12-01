# Demo script (about 6 minutes)

The silent, captioned recording is `placement_assistant_demo.webm` in this folder (open it in a
browser or VLC). Regenerate it any time with `python scripts/record_demo.py`. For a live demo,
one presenter drives the app and another narrates:

| Time | On screen | Say |
|---|---|---|
| 0:00 | Profile page | "Our assistant turns a student's resume and target role into a personalised mock interview. It runs on prompt-engineered LLM calls and a curated knowledge base - no model training." |
| 0:30 | Click **Use sample resume** | "PyMuPDF extracts the text. Before Gemini sees anything, the name, email, phone and links are removed. The profile comes back as validated JSON, and any skill that isn't in the resume is dropped. Here is the skill coverage for Software Engineer." |
| 1:30 | **Questions** -> Retrieve & generate | "We build several queries from the role's core topics, the student's projects and their skill gaps, and retrieve records with hybrid BM25 plus embedding search. Every question cites the records it came from - here's the retrieved context with scores." |
| 2:30 | **Interview** -> type an answer -> Submit | "Each answer is scored on correctness, relevance, clarity and depth with written anchors. The overall score is computed in code, not by the model. Feedback lists strengths, improvements, missed points, a model answer and a likely follow-up." |
| 4:00 | **Report** | "The report aggregates the scores, compares the resume against the role, links weak or skipped topics to resources from our question bank, and builds a 7-day plan. Scores are practice feedback, not hiring decisions." |
| 5:00 | **Prompt Lab** / **Knowledge Base** | "We compared a one-line baseline prompt with our structured rubric-plus-JSON prompt on 12 fixed answers, and we can compare retrieval modes side by side." |
| 5:45 | **About** | "Limitations: a small knowledge base and test set, text only, and LLM judges need spot-checks. Thank you." |

Tips: run `python scripts/set_gemini_key.py` before the demo so the sidebar shows "Gemini connected",
and generate the questions once beforehand to warm up the embedding cache.
