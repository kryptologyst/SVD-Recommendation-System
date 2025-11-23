"""Baseline recommendation models for comparison."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from abc import ABC, abstractmethod
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
import logging

logger = logging.getLogger(__name__)


class BaseRecommender(ABC):
    """Abstract base class for recommendation models."""
    
    @abstractmethod
    def fit(self, interactions: pd.DataFrame) -> None:
        """Fit the model to interaction data."""
        pass
    
    @abstractmethod
    def recommend(self, user_id: Union[str, int], top_k: int = 10) -> List[Tuple[Union[str, int], float]]:
        """Generate recommendations for a user."""
        pass


class PopularityRecommender(BaseRecommender):
    """Popularity-based recommender that recommends most popular items."""
    
    def __init__(self):
        """Initialize popularity recommender."""
        self.item_popularity: Optional[Dict] = None
        self.interactions: Optional[pd.DataFrame] = None
        
    def fit(self, interactions: pd.DataFrame) -> None:
        """Fit popularity model.
        
        Args:
            interactions: DataFrame with columns ['user_id', 'item_id', 'rating', 'timestamp'].
        """
        logger.info("Training popularity recommender...")
        self.interactions = interactions.copy()
        
        # Calculate item popularity (sum of ratings)
        self.item_popularity = interactions.groupby('item_id')['rating'].sum().to_dict()
        
        logger.info("Popularity recommender training completed!")
    
    def recommend(self, user_id: Union[str, int], top_k: int = 10) -> List[Tuple[Union[str, int], float]]:
        """Generate popularity-based recommendations.
        
        Args:
            user_id: User identifier.
            top_k: Number of recommendations to return.
            
        Returns:
            List of (item_id, popularity_score) tuples.
        """
        if self.item_popularity is None:
            return []
            
        # Get items user hasn't interacted with
        user_items = set(self.interactions[self.interactions['user_id'] == user_id]['item_id'])
        available_items = [(item, score) for item, score in self.item_popularity.items() 
                          if item not in user_items]
        
        # Sort by popularity and return top-k
        available_items.sort(key=lambda x: x[1], reverse=True)
        return available_items[:top_k]


class UserKNNRecommender(BaseRecommender):
    """User-based collaborative filtering using k-nearest neighbors."""
    
    def __init__(self, k: int = 50, min_support: int = 5):
        """Initialize user-kNN recommender.
        
        Args:
            k: Number of nearest neighbors to consider.
            min_support: Minimum number of common items for similarity calculation.
        """
        self.k = k
        self.min_support = min_support
        self.user_item_matrix: Optional[np.ndarray] = None
        self.user_similarity: Optional[np.ndarray] = None
        self.user_to_idx: Optional[Dict] = None
        self.item_to_idx: Optional[Dict] = None
        self.idx_to_user: Optional[Dict] = None
        self.idx_to_item: Optional[Dict] = None
        
    def fit(self, interactions: pd.DataFrame) -> None:
        """Fit user-kNN model.
        
        Args:
            interactions: DataFrame with columns ['user_id', 'item_id', 'rating', 'timestamp'].
        """
        logger.info("Training user-kNN recommender...")
        
        # Create user and item mappings
        unique_users = sorted(interactions['user_id'].unique())
        unique_items = sorted(interactions['item_id'].unique())
        
        self.user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
        self.item_to_idx = {item: idx for idx, item in enumerate(unique_items)}
        self.idx_to_user = {idx: user for user, idx in self.user_to_idx.items()}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
        
        n_users = len(unique_users)
        n_items = len(unique_items)
        
        # Create user-item matrix
        self.user_item_matrix = np.zeros((n_users, n_items))
        for _, row in interactions.iterrows():
            user_idx = self.user_to_idx[row['user_id']]
            item_idx = self.item_to_idx[row['item_id']]
            self.user_item_matrix[user_idx, item_idx] = row['rating']
        
        # Calculate user similarities
        self.user_similarity = self._calculate_user_similarities()
        
        logger.info("User-kNN recommender training completed!")
    
    def _calculate_user_similarities(self) -> np.ndarray:
        """Calculate user similarity matrix."""
        n_users = self.user_item_matrix.shape[0]
        similarity_matrix = np.zeros((n_users, n_users))
        
        for i in range(n_users):
            for j in range(i + 1, n_users):
                # Find common items
                common_items = (self.user_item_matrix[i] > 0) & (self.user_item_matrix[j] > 0)
                
                if np.sum(common_items) >= self.min_support:
                    # Calculate cosine similarity
                    user_i_ratings = self.user_item_matrix[i][common_items]
                    user_j_ratings = self.user_item_matrix[j][common_items]
                    
                    similarity = np.dot(user_i_ratings, user_j_ratings)
                    similarity /= (np.linalg.norm(user_i_ratings) * np.linalg.norm(user_j_ratings))
                    
                    similarity_matrix[i, j] = similarity
                    similarity_matrix[j, i] = similarity
        
        return similarity_matrix
    
    def recommend(self, user_id: Union[str, int], top_k: int = 10) -> List[Tuple[Union[str, int], float]]:
        """Generate user-kNN recommendations.
        
        Args:
            user_id: User identifier.
            top_k: Number of recommendations to return.
            
        Returns:
            List of (item_id, predicted_rating) tuples.
        """
        if user_id not in self.user_to_idx:
            return []
            
        user_idx = self.user_to_idx[user_id]
        user_ratings = self.user_item_matrix[user_idx]
        
        # Get similar users
        similarities = self.user_similarity[user_idx]
        similar_users = np.argsort(similarities)[::-1][1:self.k+1]  # Exclude self
        
        # Calculate predictions for unrated items
        predictions = []
        for item_idx in range(self.user_item_matrix.shape[1]):
            if user_ratings[item_idx] > 0:  # Skip already rated items
                continue
                
            # Weighted average of similar users' ratings
            weighted_sum = 0
            weight_sum = 0
            
            for similar_user_idx in similar_users:
                if similarities[similar_user_idx] > 0 and self.user_item_matrix[similar_user_idx, item_idx] > 0:
                    weighted_sum += similarities[similar_user_idx] * self.user_item_matrix[similar_user_idx, item_idx]
                    weight_sum += similarities[similar_user_idx]
            
            if weight_sum > 0:
                predicted_rating = weighted_sum / weight_sum
                item_id = self.idx_to_item[item_idx]
                predictions.append((item_id, predicted_rating))
        
        # Sort by predicted rating and return top-k
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:top_k]


class ItemKNNRecommender(BaseRecommender):
    """Item-based collaborative filtering using k-nearest neighbors."""
    
    def __init__(self, k: int = 50, min_support: int = 5):
        """Initialize item-kNN recommender.
        
        Args:
            k: Number of nearest neighbors to consider.
            min_support: Minimum number of common users for similarity calculation.
        """
        self.k = k
        self.min_support = min_support
        self.user_item_matrix: Optional[np.ndarray] = None
        self.item_similarity: Optional[np.ndarray] = None
        self.user_to_idx: Optional[Dict] = None
        self.item_to_idx: Optional[Dict] = None
        self.idx_to_user: Optional[Dict] = None
        self.idx_to_item: Optional[Dict] = None
        
    def fit(self, interactions: pd.DataFrame) -> None:
        """Fit item-kNN model.
        
        Args:
            interactions: DataFrame with columns ['user_id', 'item_id', 'rating', 'timestamp'].
        """
        logger.info("Training item-kNN recommender...")
        
        # Create user and item mappings
        unique_users = sorted(interactions['user_id'].unique())
        unique_items = sorted(interactions['item_id'].unique())
        
        self.user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
        self.item_to_idx = {item: idx for idx, item in enumerate(unique_items)}
        self.idx_to_user = {idx: user for user, idx in self.user_to_idx.items()}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
        
        n_users = len(unique_users)
        n_items = len(unique_items)
        
        # Create user-item matrix
        self.user_item_matrix = np.zeros((n_users, n_items))
        for _, row in interactions.iterrows():
            user_idx = self.user_to_idx[row['user_id']]
            item_idx = self.item_to_idx[row['item_id']]
            self.user_item_matrix[user_idx, item_idx] = row['rating']
        
        # Calculate item similarities
        self.item_similarity = self._calculate_item_similarities()
        
        logger.info("Item-kNN recommender training completed!")
    
    def _calculate_item_similarities(self) -> np.ndarray:
        """Calculate item similarity matrix."""
        n_items = self.user_item_matrix.shape[1]
        similarity_matrix = np.zeros((n_items, n_items))
        
        for i in range(n_items):
            for j in range(i + 1, n_items):
                # Find common users
                common_users = (self.user_item_matrix[:, i] > 0) & (self.user_item_matrix[:, j] > 0)
                
                if np.sum(common_users) >= self.min_support:
                    # Calculate cosine similarity
                    item_i_ratings = self.user_item_matrix[common_users, i]
                    item_j_ratings = self.user_item_matrix[common_users, j]
                    
                    similarity = np.dot(item_i_ratings, item_j_ratings)
                    similarity /= (np.linalg.norm(item_i_ratings) * np.linalg.norm(item_j_ratings))
                    
                    similarity_matrix[i, j] = similarity
                    similarity_matrix[j, i] = similarity
        
        return similarity_matrix
    
    def recommend(self, user_id: Union[str, int], top_k: int = 10) -> List[Tuple[Union[str, int], float]]:
        """Generate item-kNN recommendations.
        
        Args:
            user_id: User identifier.
            top_k: Number of recommendations to return.
            
        Returns:
            List of (item_id, predicted_rating) tuples.
        """
        if user_id not in self.user_to_idx:
            return []
            
        user_idx = self.user_to_idx[user_id]
        user_ratings = self.user_item_matrix[user_idx]
        
        # Calculate predictions for unrated items
        predictions = []
        for item_idx in range(self.user_item_matrix.shape[1]):
            if user_ratings[item_idx] > 0:  # Skip already rated items
                continue
                
            # Weighted average of similar items' ratings
            weighted_sum = 0
            weight_sum = 0
            
            similarities = self.item_similarity[item_idx]
            similar_items = np.argsort(similarities)[::-1][:self.k]
            
            for similar_item_idx in similar_items:
                if similarities[similar_item_idx] > 0 and user_ratings[similar_item_idx] > 0:
                    weighted_sum += similarities[similar_item_idx] * user_ratings[similar_item_idx]
                    weight_sum += similarities[similar_item_idx]
            
            if weight_sum > 0:
                predicted_rating = weighted_sum / weight_sum
                item_id = self.idx_to_item[item_idx]
                predictions.append((item_id, predicted_rating))
        
        # Sort by predicted rating and return top-k
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:top_k]
