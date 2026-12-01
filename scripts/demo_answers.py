"""Scripted answers for the bundled fictional sample resume (used by record_demo.py and
live_check.py). Project answers follow the project the question actually names."""

from __future__ import annotations

PROJECT_ANSWERS = {
    "smart attendance": (
        "The Smart Attendance System replaced slow manual roll-calls for a class of 60 students. "
        "I was responsible for the backend: I designed the Flask REST API and the MySQL schema. "
        "I chose OpenCV because its face detection was reliable and free, and Flask because the API was small. "
        "One challenge was false matches in poor lighting, so I added a confidence threshold and a manual override. "
        "As a result attendance took about 10 minutes less per lecture, and I learned to design the schema before coding."
    ),
    "movie recommendation": (
        "The Movie Recommendation Engine helped users find films they would like on the MovieLens dataset. "
        "I built the content-based and collaborative-filtering models with Pandas and scikit-learn and served them through FastAPI. "
        "I chose FastAPI because it is fast and documents the API automatically, and I added caching because computing similarities "
        "on every request was slow. The challenge was cold start for new users, so I fell back to popular movies. "
        "As a result responses became much faster and precision@10 beat a popularity baseline; I learned to evaluate offline before building the API."
    ),
    "lost-and-found": (
        "The Campus Lost-and-Found Portal let students post and claim lost items instead of searching chat groups. "
        "I built the Node.js backend with JWT authentication and the PostgreSQL schema, while a teammate built the React frontend. "
        "I chose PostgreSQL because users, items and claims are relational, and Docker so the app ran the same on the college server. "
        "For persistence I kept the database data and uploaded images in Docker volumes outside the containers, and took nightly pg_dump backups. "
        "The challenge was images filling the disk, so I resized them on upload. As a result we ran a two-week pilot with over 300 users, "
        "and I learned to plan storage and backups early."
    ),
}
BEHAVIORAL_ANSWER = (
    "During our third-year mini project a teammate wanted MongoDB while I preferred MySQL. "
    "I was leading the backend, so I first asked him to explain his reasons and learned he was worried about schema changes. "
    "I suggested we list our real queries and build a small prototype of both. Most queries were joins, so we agreed on MySQL "
    "with a JSON column for flexible metadata. We finished the backend a week early, and I learned that comparing options with data "
    "works better than arguing opinions."
)
HR_ANSWER = (
    "I am a final-year Computer Science student focused on backend development and machine learning. "
    "In my internship I wrote Python ETL scripts that loaded two million records into PostgreSQL and added tests that cut failures by 30 percent. "
    "I enjoy building complete systems, like my attendance project, and I want a role where I can grow into designing reliable services."
)


def answer_for(question: str, category: str, retriever) -> str:
    q = question.lower()
    if category == "project":
        for key, text in PROJECT_ANSWERS.items():
            if key in q:
                return text
        return PROJECT_ANSWERS["smart attendance"]
    if category == "behavioral":
        return BEHAVIORAL_ANSWER
    if category == "hr":
        return HR_ANSWER
    hits = retriever.search(question, k=1)
    if not hits:
        return "I would explain the core idea, give an example from my projects and mention a trade-off."
    sentences = [s.strip() for s in hits[0].record.answer.split(". ") if s.strip()]
    return ". ".join(sentences[:3]).rstrip(".") + "."
