"""Data utilities and evaluation metrics for recommendation systems."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from sklearn.model_selection import train_test_split
import logging

logger = logging.getLogger(__name__)


def generate_synthetic_data(
    n_users: int = 1000,
    n_items: int = 500,
    n_interactions: int = 10000,
    rating_range: Tuple[float, float] = (1.0, 5.0),
    random_seed: int = 42
) -> pd.DataFrame:
    """Generate synthetic interaction data for testing.
    
    Args:
        n_users: Number of users.
        n_items: Number of items.
        n_interactions: Number of interactions to generate.
        rating_range: Range of ratings (min, max).
        random_seed: Random seed for reproducibility.
        
    Returns:
        DataFrame with columns ['user_id', 'item_id', 'rating', 'timestamp'].
    """
    np.random.seed(random_seed)
    
    # Generate user and item IDs
    user_ids = [f"user_{i:04d}" for i in range(n_users)]
    item_ids = [f"item_{i:04d}" for i in range(n_items)]
    
    # Generate interactions with some popularity bias
    interactions = []
    
    # Create popularity distribution (some items more popular than others)
    item_popularity = np.random.pareto(1.2, n_items)
    item_popularity = item_popularity / item_popularity.sum()
    
    for _ in range(n_interactions):
        user_id = np.random.choice(user_ids)
        item_id = np.random.choice(item_ids, p=item_popularity)
        
        # Generate rating with some user-item affinity
        base_rating = np.random.uniform(*rating_range)
        
        # Add some noise
        rating = np.clip(base_rating + np.random.normal(0, 0.5), *rating_range)
        
        # Generate timestamp (last 30 days)
        timestamp = np.random.uniform(0, 30 * 24 * 3600)  # seconds
        
        interactions.append({
            'user_id': user_id,
            'item_id': item_id,
            'rating': rating,
            'timestamp': timestamp
        })
    
    df = pd.DataFrame(interactions)
    
    # Remove duplicate user-item pairs (keep latest)
    df = df.sort_values('timestamp').drop_duplicates(['user_id', 'item_id'], keep='last')
    
    logger.info(f"Generated {len(df)} interactions for {n_users} users and {n_items} items")
    return df


def split_data_temporal(
    interactions: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
    min_interactions_per_user: int = 5
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data temporally for evaluation.
    
    Args:
        interactions: Interaction DataFrame.
        test_size: Fraction of data for testing.
        val_size: Fraction of data for validation.
        min_interactions_per_user: Minimum interactions per user to include.
        
    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    # Filter users with minimum interactions
    user_counts = interactions['user_id'].value_counts()
    valid_users = user_counts[user_counts >= min_interactions_per_user].index
    interactions = interactions[interactions['user_id'].isin(valid_users)]
    
    # Sort by timestamp
    interactions = interactions.sort_values('timestamp')
    
    # Split temporally
    n_total = len(interactions)
    n_test = int(n_total * test_size)
    n_val = int(n_total * val_size)
    
    train_df = interactions.iloc[:-n_test-n_val]
    val_df = interactions.iloc[-n_test-n_val:-n_test]
    test_df = interactions.iloc[-n_test:]
    
    logger.info(f"Data split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    return train_df, val_df, test_df


def split_data_random(
    interactions: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
    min_interactions_per_user: int = 5
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data randomly for evaluation.
    
    Args:
        interactions: Interaction DataFrame.
        test_size: Fraction of data for testing.
        val_size: Fraction of data for validation.
        min_interactions_per_user: Minimum interactions per user to include.
        
    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    # Filter users with minimum interactions
    user_counts = interactions['user_id'].value_counts()
    valid_users = user_counts[user_counts >= min_interactions_per_user].index
    interactions = interactions[interactions['user_id'].isin(valid_users)]
    
    # Random split
    train_df, temp_df = train_test_split(
        interactions, 
        test_size=test_size + val_size, 
        random_state=42
    )
    
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_size / (test_size + val_size),
        random_state=42
    )
    
    logger.info(f"Data split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    return train_df, val_df, test_df


class RecommendationEvaluator:
    """Evaluator for recommendation models."""
    
    def __init__(self, k_values: List[int] = [5, 10, 20]):
        """Initialize evaluator.
        
        Args:
            k_values: List of k values for top-k metrics.
        """
        self.k_values = k_values
        
    def _get_user_items(self, interactions: pd.DataFrame, user_id: Union[str, int]) -> set:
        """Get items that user has interacted with."""
        return set(interactions[interactions['user_id'] == user_id]['item_id'])
    
    def _calculate_precision_at_k(self, recommended_items: List, relevant_items: set, k: int) -> float:
        """Calculate Precision@K."""
        if k == 0:
            return 0.0
        recommended_k = recommended_items[:k]
        relevant_recommended = len(set(recommended_k) & relevant_items)
        return relevant_recommended / k
    
    def _calculate_recall_at_k(self, recommended_items: List, relevant_items: set, k: int) -> float:
        """Calculate Recall@K."""
        if len(relevant_items) == 0:
            return 0.0
        recommended_k = recommended_items[:k]
        relevant_recommended = len(set(recommended_k) & relevant_items)
        return relevant_recommended / len(relevant_items)
    
    def _calculate_map_at_k(self, recommended_items: List, relevant_items: set, k: int) -> float:
        """Calculate MAP@K."""
        if len(relevant_items) == 0:
            return 0.0
            
        recommended_k = recommended_items[:k]
        precision_sum = 0.0
        relevant_count = 0
        
        for i, item in enumerate(recommended_k):
            if item in relevant_items:
                relevant_count += 1
                precision_sum += relevant_count / (i + 1)
        
        return precision_sum / len(relevant_items) if len(relevant_items) > 0 else 0.0
    
    def _calculate_ndcg_at_k(self, recommended_items: List, relevant_items: set, k: int) -> float:
        """Calculate NDCG@K."""
        if len(relevant_items) == 0:
            return 0.0
            
        recommended_k = recommended_items[:k]
        
        # Calculate DCG
        dcg = 0.0
        for i, item in enumerate(recommended_k):
            if item in relevant_items:
                dcg += 1.0 / np.log2(i + 2)  # i+2 because log2(1) = 0
        
        # Calculate IDCG (ideal DCG)
        idcg = 0.0
        for i in range(min(len(relevant_items), k)):
            idcg += 1.0 / np.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0.0
    
    def _calculate_hit_rate_at_k(self, recommended_items: List, relevant_items: set, k: int) -> float:
        """Calculate Hit Rate@K."""
        if len(relevant_items) == 0:
            return 0.0
        recommended_k = recommended_items[:k]
        return 1.0 if len(set(recommended_k) & relevant_items) > 0 else 0.0
    
    def evaluate_model(self, model, test_interactions: pd.DataFrame, 
                      train_interactions: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        """Evaluate a recommendation model.
        
        Args:
            model: Trained recommendation model.
            test_interactions: Test interaction data.
            train_interactions: Training interaction data (for excluding seen items).
            
        Returns:
            Dictionary of evaluation metrics.
        """
        logger.info("Evaluating model...")
        
        metrics = {}
        
        # Calculate metrics for each k value
        for k in self.k_values:
            precisions = []
            recalls = []
            maps = []
            ndcgs = []
            hit_rates = []
            
            # Evaluate for each user in test set
            test_users = test_interactions['user_id'].unique()
            
            for user_id in test_users:
                # Get user's relevant items from test set
                user_test_items = self._get_user_items(test_interactions, user_id)
                
                if len(user_test_items) == 0:
                    continue
                
                # Get recommendations
                recommendations = model.recommend(user_id, top_k=k)
                recommended_items = [item_id for item_id, _ in recommendations]
                
                # Calculate metrics
                precisions.append(self._calculate_precision_at_k(recommended_items, user_test_items, k))
                recalls.append(self._calculate_recall_at_k(recommended_items, user_test_items, k))
                maps.append(self._calculate_map_at_k(recommended_items, user_test_items, k))
                ndcgs.append(self._calculate_ndcg_at_k(recommended_items, user_test_items, k))
                hit_rates.append(self._calculate_hit_rate_at_k(recommended_items, user_test_items, k))
            
            # Average metrics across users
            metrics[f'precision@{k}'] = np.mean(precisions) if precisions else 0.0
            metrics[f'recall@{k}'] = np.mean(recalls) if recalls else 0.0
            metrics[f'map@{k}'] = np.mean(maps) if maps else 0.0
            metrics[f'ndcg@{k}'] = np.mean(ndcgs) if ndcgs else 0.0
            metrics[f'hit_rate@{k}'] = np.mean(hit_rates) if hit_rates else 0.0
        
        logger.info("Model evaluation completed!")
        return metrics
    
    def calculate_coverage(self, model, test_interactions: pd.DataFrame, 
                         train_interactions: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        """Calculate coverage metrics.
        
        Args:
            model: Trained recommendation model.
            test_interactions: Test interaction data.
            train_interactions: Training interaction data.
            
        Returns:
            Dictionary of coverage metrics.
        """
        logger.info("Calculating coverage metrics...")
        
        all_items = set(test_interactions['item_id'].unique())
        if train_interactions is not None:
            all_items.update(train_interactions['item_id'].unique())
        
        recommended_items = set()
        test_users = test_interactions['user_id'].unique()
        
        for user_id in test_users:
            recommendations = model.recommend(user_id, top_k=10)
            recommended_items.update([item_id for item_id, _ in recommendations])
        
        catalog_coverage = len(recommended_items) / len(all_items)
        
        return {
            'catalog_coverage': catalog_coverage,
            'recommended_items': len(recommended_items),
            'total_items': len(all_items)
        }
    
    def calculate_diversity(self, model, test_interactions: pd.DataFrame) -> Dict[str, float]:
        """Calculate diversity metrics.
        
        Args:
            model: Trained recommendation model.
            test_interactions: Test interaction data.
            
        Returns:
            Dictionary of diversity metrics.
        """
        logger.info("Calculating diversity metrics...")
        
        similarities = []
        test_users = test_interactions['user_id'].unique()
        
        for user_id in test_users:
            recommendations = model.recommend(user_id, top_k=10)
            recommended_items = [item_id for item_id, _ in recommendations]
            
            # Calculate pairwise similarities (simplified - using item IDs)
            # In practice, you'd use item embeddings or content features
            for i in range(len(recommended_items)):
                for j in range(i + 1, len(recommended_items)):
                    # Simple similarity based on item ID similarity (for demo)
                    item1, item2 = recommended_items[i], recommended_items[j]
                    similarity = 1.0 if item1 == item2 else 0.0
                    similarities.append(similarity)
        
        intra_list_diversity = 1.0 - np.mean(similarities) if similarities else 0.0
        
        return {
            'intra_list_diversity': intra_list_diversity
        }
