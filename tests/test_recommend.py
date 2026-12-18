import unittest
import numpy as np
import pandas as pd
from src.recommend import recommend_for_user, find_similar_books_by_book, lookup_books

class RecommendationTests(unittest.TestCase):
    def setUp(self):
        self.model = dict(user_map={1: 0}, item_map={10: 0, 20: 1, 30: 2},
                          item_ids=np.array([10, 20, 30]),
                          user_factors=np.array([[1., 0.]]),
                          item_components=np.array([[1., .8, 0.], [0., .2, 1.]]),
                          interactions={1: {10}})
    def test_personalized(self):
        self.assertEqual([x[0] for x in recommend_for_user(self.model, 1)], [20, 30])
        self.assertEqual(recommend_for_user(self.model, 99), [])
        self.assertEqual(recommend_for_user(self.model, 1, 0), [])
    def test_similarity(self):
        self.assertEqual([x[0] for x in find_similar_books_by_book(self.model, 10)], [20, 30])
        self.assertEqual(find_similar_books_by_book(self.model, 99), [])
    def test_literal_search(self):
        books = pd.DataFrame({"title": ["Book [1]", "Book 2"]})
        self.assertEqual(lookup_books(books, "[")["title"].tolist(), ["Book [1]"])
