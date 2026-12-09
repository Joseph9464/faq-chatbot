"""Original TF-IDF FAQ baseline retained as a standalone example."""

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class FAQRetriever:
    def __init__(self, data_path: str | Path):
        self.data_path = data_path
        self.faqs = self._load_data()
        self.questions = [faq["question"] for faq in self.faqs]
        self.answers = [faq["answer"] for faq in self.faqs]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.question_vectors = self.vectorizer.fit_transform(self.questions)

    def _load_data(self) -> list:
        with Path(self.data_path).open(encoding="utf-8") as file:
            return json.load(file).get("faqs", [])

    def get_best_answer(self, user_query: str, threshold: float = 0.3) -> str:
        """Return the closest FAQ answer or refer the user to support."""
        query_vector = self.vectorizer.transform([user_query])
        similarities = cosine_similarity(query_vector, self.question_vectors).flatten()
        best_match = np.argmax(similarities)
        if similarities[best_match] < threshold:
            return (
                "I'm sorry, I couldn't find an answer to your question. "
                "Would you like to speak with our support team at support@calder.com?"
            )
        return self.answers[best_match]
