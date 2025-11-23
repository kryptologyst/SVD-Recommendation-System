"""Core SVD++ model implementation."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class SVDPlusPlusConfig:
    """Configuration for SVD++ model."""
    
    embedding_dim: int = 50
    reg_param: float = 0.01
    n_iter: int = 100
    learning_rate: float = 0.01
    random_seed: int = 42
    verbose: bool = True


class SVDPlusPlus:
    """SVD++ model for collaborative filtering with implicit feedback.
    
    SVD++ extends traditional SVD by incorporating implicit feedback (clicks, views, purchases)
    to improve recommendation quality, especially when explicit ratings are sparse.
    
    References:
        Koren, Y. (2008). Factorization meets the neighborhood: a multifaceted 
        collaborative filtering model. KDD '08.
    """
    
    def __init__(self, config: SVDPlusPlusConfig):
        """Initialize SVD++ model.
        
        Args:
            config: Model configuration parameters.
        """
        self.config = config
        self.n_users: Optional[int] = None
        self.n_items: Optional[int] = None
        
        # Model parameters
        self.user_embedding: Optional[np.ndarray] = None
        self.item_embedding: Optional[np.ndarray] = None
        self.user_bias: Optional[np.ndarray] = None
        self.item_bias: Optional[np.ndarray] = None
        self.global_bias: Optional[float] = None
        
        # Implicit feedback parameters
        self.y: Optional[np.ndarray] = None  # Implicit feedback embeddings
        
        # Training data
        self.interactions: Optional[pd.DataFrame] = None
        self.user_item_matrix: Optional[np.ndarray] = None
        
        # Set random seed for reproducibility
        np.random.seed(config.random_seed)
        
    def _initialize_parameters(self) -> None:
        """Initialize model parameters."""
        if self.n_users is None or self.n_items is None:
            raise ValueError("Model must be fitted before parameter initialization")
            
        # Initialize embeddings with small random values
        init_std = 0.1
        self.user_embedding = np.random.normal(0, init_std, (self.n_users, self.config.embedding_dim))
        self.item_embedding = np.random.normal(0, init_std, (self.n_items, self.config.embedding_dim))
        
        # Initialize bias terms
        self.user_bias = np.zeros(self.n_users)
        self.item_bias = np.zeros(self.n_items)
        self.global_bias = 0.0
        
        # Initialize implicit feedback embeddings
        self.y = np.random.normal(0, init_std, (self.n_items, self.config.embedding_dim))
        
    def _get_user_interactions(self, user_idx: int) -> np.ndarray:
        """Get items that user has interacted with (implicit feedback).
        
        Args:
            user_idx: User index.
            
        Returns:
            Array of item indices that user has interacted with.
        """
        return np.where(self.user_item_matrix[user_idx] > 0)[0]
    
    def _predict_single(self, user_idx: int, item_idx: int) -> float:
        """Predict rating for a single user-item pair.
        
        Args:
            user_idx: User index.
            item_idx: Item index.
            
        Returns:
            Predicted rating.
        """
        # Base prediction: global bias + user bias + item bias
        prediction = self.global_bias + self.user_bias[user_idx] + self.item_bias[item_idx]
        
        # Add user-item interaction
        prediction += np.dot(self.user_embedding[user_idx], self.item_embedding[item_idx])
        
        # Add implicit feedback component
        user_interactions = self._get_user_interactions(user_idx)
        if len(user_interactions) > 0:
            implicit_sum = np.sum(self.y[user_interactions], axis=0)
            prediction += np.dot(self.user_embedding[user_idx], implicit_sum) / np.sqrt(len(user_interactions))
            
        return prediction
    
    def fit(self, interactions: pd.DataFrame) -> None:
        """Fit SVD++ model to interaction data.
        
        Args:
            interactions: DataFrame with columns ['user_id', 'item_id', 'rating', 'timestamp'].
        """
        logger.info("Starting SVD++ training...")
        
        # Store interactions
        self.interactions = interactions.copy()
        
        # Create user and item mappings
        unique_users = sorted(interactions['user_id'].unique())
        unique_items = sorted(interactions['item_id'].unique())
        
        self.user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
        self.item_to_idx = {item: idx for idx, item in enumerate(unique_items)}
        self.idx_to_user = {idx: user for user, idx in self.user_to_idx.items()}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
        
        self.n_users = len(unique_users)
        self.n_items = len(unique_items)
        
        # Create user-item matrix
        self.user_item_matrix = np.zeros((self.n_users, self.n_items))
        for _, row in interactions.iterrows():
            user_idx = self.user_to_idx[row['user_id']]
            item_idx = self.item_to_idx[row['item_id']]
            self.user_item_matrix[user_idx, item_idx] = row['rating']
        
        # Initialize parameters
        self._initialize_parameters()
        
        # Calculate global bias
        self.global_bias = np.mean(self.user_item_matrix[self.user_item_matrix > 0])
        
        # Training loop
        for epoch in range(self.config.n_iter):
            total_loss = 0.0
            n_samples = 0
            
            for _, row in interactions.iterrows():
                user_idx = self.user_to_idx[row['user_id']]
                item_idx = self.item_to_idx[row['item_id']]
                rating = row['rating']
                
                # Skip zero ratings (no interaction)
                if rating <= 0:
                    continue
                    
                # Get user interactions for implicit feedback
                user_interactions = self._get_user_interactions(user_idx)
                
                # Calculate prediction
                prediction = self._predict_single(user_idx, item_idx)
                
                # Calculate error
                error = rating - prediction
                total_loss += error ** 2
                n_samples += 1
                
                # Update parameters using gradient descent
                self._update_parameters(user_idx, item_idx, error, user_interactions)
            
            avg_loss = total_loss / n_samples if n_samples > 0 else 0
            
            if self.config.verbose and epoch % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{self.config.n_iter}, Loss: {avg_loss:.4f}")
        
        logger.info("SVD++ training completed!")
    
    def _update_parameters(self, user_idx: int, item_idx: int, error: float, 
                          user_interactions: np.ndarray) -> None:
        """Update model parameters using gradient descent.
        
        Args:
            user_idx: User index.
            item_idx: Item index.
            error: Prediction error.
            user_interactions: Items that user has interacted with.
        """
        lr = self.config.learning_rate
        reg = self.config.reg_param
        
        # Update user embedding
        user_grad = error * self.item_embedding[item_idx]
        if len(user_interactions) > 0:
            implicit_sum = np.sum(self.y[user_interactions], axis=0)
            user_grad += error * implicit_sum / np.sqrt(len(user_interactions))
        user_grad -= reg * self.user_embedding[user_idx]
        self.user_embedding[user_idx] += lr * user_grad
        
        # Update item embedding
        item_grad = error * self.user_embedding[user_idx]
        item_grad -= reg * self.item_embedding[item_idx]
        self.item_embedding[item_idx] += lr * item_grad
        
        # Update bias terms
        self.user_bias[user_idx] += lr * (error - reg * self.user_bias[user_idx])
        self.item_bias[item_idx] += lr * (error - reg * self.item_bias[item_idx])
        
        # Update implicit feedback embeddings
        if len(user_interactions) > 0:
            for interaction_item in user_interactions:
                y_grad = error * self.user_embedding[user_idx] / np.sqrt(len(user_interactions))
                y_grad -= reg * self.y[interaction_item]
                self.y[interaction_item] += lr * y_grad
    
    def predict(self, user_id: Union[str, int], item_id: Union[str, int]) -> float:
        """Predict rating for a user-item pair.
        
        Args:
            user_id: User identifier.
            item_id: Item identifier.
            
        Returns:
            Predicted rating.
        """
        if user_id not in self.user_to_idx or item_id not in self.item_to_idx:
            return self.global_bias
            
        user_idx = self.user_to_idx[user_id]
        item_idx = self.item_to_idx[item_id]
        
        return self._predict_single(user_idx, item_idx)
    
    def recommend(self, user_id: Union[str, int], top_k: int = 10, 
                  exclude_interacted: bool = True) -> List[Tuple[Union[str, int], float]]:
        """Generate top-k recommendations for a user.
        
        Args:
            user_id: User identifier.
            top_k: Number of recommendations to return.
            exclude_interacted: Whether to exclude items user has already interacted with.
            
        Returns:
            List of (item_id, predicted_rating) tuples.
        """
        if user_id not in self.user_to_idx:
            return []
            
        user_idx = self.user_to_idx[user_id]
        predictions = []
        
        for item_id, item_idx in self.item_to_idx.items():
            if exclude_interacted and self.user_item_matrix[user_idx, item_idx] > 0:
                continue
                
            rating = self._predict_single(user_idx, item_idx)
            predictions.append((item_id, rating))
        
        # Sort by predicted rating and return top-k
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:top_k]
    
    def get_similar_items(self, item_id: Union[str, int], top_k: int = 10) -> List[Tuple[Union[str, int], float]]:
        """Find items similar to the given item based on embeddings.
        
        Args:
            item_id: Item identifier.
            top_k: Number of similar items to return.
            
        Returns:
            List of (item_id, similarity_score) tuples.
        """
        if item_id not in self.item_to_idx:
            return []
            
        item_idx = self.item_to_idx[item_id]
        similarities = []
        
        for other_item_id, other_item_idx in self.item_to_idx.items():
            if other_item_id == item_id:
                continue
                
            # Calculate cosine similarity
            similarity = np.dot(self.item_embedding[item_idx], self.item_embedding[other_item_idx])
            similarity /= (np.linalg.norm(self.item_embedding[item_idx]) * 
                          np.linalg.norm(self.item_embedding[other_item_idx]))
            
            similarities.append((other_item_id, similarity))
        
        # Sort by similarity and return top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def get_user_profile(self, user_id: Union[str, int]) -> Dict:
        """Get user profile information.
        
        Args:
            user_id: User identifier.
            
        Returns:
            Dictionary with user profile information.
        """
        if user_id not in self.user_to_idx:
            return {}
            
        user_idx = self.user_to_idx[user_id]
        user_interactions = self._get_user_interactions(user_idx)
        
        return {
            'user_id': user_id,
            'bias': self.user_bias[user_idx],
            'n_interactions': len(user_interactions),
            'interacted_items': [self.idx_to_item[idx] for idx in user_interactions],
            'embedding_norm': np.linalg.norm(self.user_embedding[user_idx])
        }
