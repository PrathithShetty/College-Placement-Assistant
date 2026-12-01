"""AI-Powered College Placement Preparation Assistant.

Pipeline (see README.md, "Data contracts"):

    Resume PDF -> profile.json -> role + profile + retrieved context
    -> questions[] -> answers[] -> evaluation.json -> final report

Module ownership follows the Review 1 team allocation:

* ``resume``     - Task 1: Resume Analysis & Student Profiling
* ``rag``        - Task 2: RAG & Interview Question Retrieval
* ``interview``  - Task 3: Mock Interview & Answer Evaluation
* ``report`` / ``experiments`` / ``app.py`` - Task 4: Reporting, Personalization
  & Prompt Evaluation
"""

__version__ = "1.0.0"
