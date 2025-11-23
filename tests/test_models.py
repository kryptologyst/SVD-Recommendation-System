"""Unit tests for SVD++ recommendation system."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch

from src.models import SVDPlusPlus, SVDPlusPlusConfig
from src.baselines import PopularityRecommender, UserKNNRecommender, ItemKNNRecommender
from src.evaluation import RecommendationEvaluator, generate_synthetic_data, split_data_temporal
from src.config import DataConfig, ModelConfig, EvaluationConfig, ExperimentConfig


class TestSVDPlusPlus:
    """Test cases for SVD++ model."""
    
    def setup_method(self):
        """Set up test data."""
        self.config = SVDPlusPlusConfig(
            embedding_dim=5,
            reg_param=0.01,
            n_iter=10,
            learning_rate=0.01,
            random_seed=42,
            verbose=False
        )
        self.model = SVDPlusPlus(self.config)
        
        # Create simple test data
        self.interactions = pd.DataFrame({
            'user_id': ['user1', 'user1', 'user2', 'user2', 'user3'],
            'item_id': ['item1', 'item2', 'item1', 'item3', 'item2'],
            'rating': [4.0, 3.0, 5.0, 2.0, 4.5],
            'timestamp': [1, 2, 3, 4, 5]
        })
    
    def test_initialization(self):
        """Test model initialization."""
        assert self.model.config == self.config
        assert self.model.n_users is None
        assert self.model.n_items is None
        assert self.model.user_embedding is None
        assert self.model.item_embedding is None
    
    def test_fit(self):
        """Test model fitting."""
        self.model.fit(self.interactions)
        
        assert self.model.n_users == 3
        assert self.model.n_items == 3
        assert self.model.user_embedding is not None
        assert self.model.item_embedding is not None
        assert self.model.user_embedding.shape == (3, 5)
        assert self.model.item_embedding.shape == (3, 5)
    
    def test_predict(self):
        """Test prediction functionality."""
        self.model.fit(self.interactions)
        
        # Test prediction for existing user-item pair
        prediction = self.model.predict('user1', 'item1')
        assert isinstance(prediction, float)
        
        # Test prediction for non-existing user
        prediction = self.model.predict('nonexistent_user', 'item1')
        assert prediction == self.model.global_bias
    
    def test_recommend(self):
        """Test recommendation generation."""
        self.model.fit(self.interactions)
        
        recommendations = self.model.recommend('user1', top_k=2)
        
        assert len(recommendations) <= 2
        assert all(isinstance(item_id, str) for item_id, _ in recommendations)
        assert all(isinstance(score, float) for _, score in recommendations)
    
    def test_get_similar_items(self):
        """Test similar items functionality."""
        self.model.fit(self.interactions)
        
        similar_items = self.model.get_similar_items('item1', top_k=2)
        
        assert len(similar_items) <= 2
        assert all(isinstance(item_id, str) for item_id, _ in similar_items)
        assert all(isinstance(similarity, float) for _, similarity in similar_items)
    
    def test_get_user_profile(self):
        """Test user profile functionality."""
        self.model.fit(self.interactions)
        
        profile = self.model.get_user_profile('user1')
        
        assert 'user_id' in profile
        assert 'bias' in profile
        assert 'n_interactions' in profile
        assert 'interacted_items' in profile
        assert 'embedding_norm' in profile
        assert profile['user_id'] == 'user1'


class TestBaselineModels:
    """Test cases for baseline models."""
    
    def setup_method(self):
        """Set up test data."""
        self.interactions = pd.DataFrame({
            'user_id': ['user1', 'user1', 'user2', 'user2', 'user3'],
            'item_id': ['item1', 'item2', 'item1', 'item3', 'item2'],
            'rating': [4.0, 3.0, 5.0, 2.0, 4.5],
            'timestamp': [1, 2, 3, 4, 5]
        })
    
    def test_popularity_recommender(self):
        """Test popularity recommender."""
        model = PopularityRecommender()
        model.fit(self.interactions)
        
        recommendations = model.recommend('user1', top_k=2)
        
        assert len(recommendations) <= 2
        assert all(isinstance(item_id, str) for item_id, _ in recommendations)
        assert all(isinstance(score, float) for _, score in recommendations)
    
    def test_user_knn_recommender(self):
        """Test user-kNN recommender."""
        model = UserKNNRecommender(k=2, min_support=1)
        model.fit(self.interactions)
        
        recommendations = model.recommend('user1', top_k=2)
        
        assert len(recommendations) <= 2
        assert all(isinstance(item_id, str) for item_id, _ in recommendations)
        assert all(isinstance(score, float) for _, score in recommendations)
    
    def test_item_knn_recommender(self):
        """Test item-kNN recommender."""
        model = ItemKNNRecommender(k=2, min_support=1)
        model.fit(self.interactions)
        
        recommendations = model.recommend('user1', top_k=2)
        
        assert len(recommendations) <= 2
        assert all(isinstance(item_id, str) for item_id, _ in recommendations)
        assert all(isinstance(score, float) for _, score in recommendations)


class TestEvaluation:
    """Test cases for evaluation metrics."""
    
    def setup_method(self):
        """Set up test data."""
        self.interactions = pd.DataFrame({
            'user_id': ['user1', 'user1', 'user2', 'user2', 'user3', 'user3'],
            'item_id': ['item1', 'item2', 'item1', 'item3', 'item2', 'item4'],
            'rating': [4.0, 3.0, 5.0, 2.0, 4.5, 3.5],
            'timestamp': [1, 2, 3, 4, 5, 6]
        })
        
        self.train_df = self.interactions.iloc[:4]
        self.test_df = self.interactions.iloc[4:]
        
        self.evaluator = RecommendationEvaluator(k_values=[5, 10])
    
    def test_generate_synthetic_data(self):
        """Test synthetic data generation."""
        data = generate_synthetic_data(n_users=10, n_items=5, n_interactions=20, random_seed=42)
        
        assert len(data) <= 20
        assert 'user_id' in data.columns
        assert 'item_id' in data.columns
        assert 'rating' in data.columns
        assert 'timestamp' in data.columns
        assert data['rating'].min() >= 1.0
        assert data['rating'].max() <= 5.0
    
    def test_split_data_temporal(self):
        """Test temporal data splitting."""
        train_df, val_df, test_df = split_data_temporal(
            self.interactions, test_size=0.2, val_size=0.1
        )
        
        assert len(train_df) + len(val_df) + len(test_df) == len(self.interactions)
        assert len(train_df) > 0
        assert len(test_df) > 0
    
    def test_evaluate_model(self):
        """Test model evaluation."""
        # Create a simple mock model
        class MockModel:
            def fit(self, data):
                pass
            
            def recommend(self, user_id, top_k=10):
                return [('item1', 4.0), ('item2', 3.0)]
        
        model = MockModel()
        model.fit(self.train_df)
        
        metrics = self.evaluator.evaluate_model(model, self.test_df, self.train_df)
        
        assert 'precision@5' in metrics
        assert 'recall@5' in metrics
        assert 'precision@10' in metrics
        assert 'recall@10' in metrics
        assert all(isinstance(v, float) for v in metrics.values())
    
    def test_calculate_coverage(self):
        """Test coverage calculation."""
        class MockModel:
            def recommend(self, user_id, top_k=10):
                return [('item1', 4.0), ('item2', 3.0)]
        
        model = MockModel()
        coverage = self.evaluator.calculate_coverage(model, self.test_df, self.train_df)
        
        assert 'catalog_coverage' in coverage
        assert 'recommended_items' in coverage
        assert 'total_items' in coverage
        assert 0 <= coverage['catalog_coverage'] <= 1
    
    def test_calculate_diversity(self):
        """Test diversity calculation."""
        class MockModel:
            def recommend(self, user_id, top_k=10):
                return [('item1', 4.0), ('item2', 3.0)]
        
        model = MockModel()
        diversity = self.evaluator.calculate_diversity(model, self.test_df)
        
        assert 'intra_list_diversity' in diversity
        assert 0 <= diversity['intra_list_diversity'] <= 1


class TestConfiguration:
    """Test cases for configuration management."""
    
    def test_data_config(self):
        """Test data configuration."""
        config = DataConfig()
        
        assert config.n_users == 1000
        assert config.n_items == 500
        assert config.test_size == 0.2
        assert config.random_seed == 42
    
    def test_model_config(self):
        """Test model configuration."""
        config = ModelConfig()
        
        assert config.embedding_dim == 50
        assert config.reg_param == 0.01
        assert config.n_iter == 100
        assert config.random_seed == 42
    
    def test_evaluation_config(self):
        """Test evaluation configuration."""
        config = EvaluationConfig()
        
        assert config.k_values == [5, 10, 20]
        assert 'precision' in config.metrics
        assert 'recall' in config.metrics
    
    def test_experiment_config(self):
        """Test experiment configuration."""
        config = ExperimentConfig(
            data=DataConfig(),
            model=ModelConfig(),
            evaluation=EvaluationConfig()
        )
        
        assert config.experiment_name == "svd_plus_plus_experiment"
        assert config.output_dir == "results"
        assert config.save_model is True


if __name__ == "__main__":
    pytest.main([__file__])
