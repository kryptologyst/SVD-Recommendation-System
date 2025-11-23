"""Configuration management for the recommendation system."""

import yaml
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class DataConfig:
    """Data configuration."""
    
    n_users: int = 1000
    n_items: int = 500
    n_interactions: int = 10000
    rating_range: tuple = (1.0, 5.0)
    test_size: float = 0.2
    val_size: float = 0.1
    min_interactions_per_user: int = 5
    split_method: str = "temporal"  # "temporal" or "random"
    random_seed: int = 42


@dataclass
class ModelConfig:
    """Model configuration."""
    
    # SVD++ parameters
    embedding_dim: int = 50
    reg_param: float = 0.01
    n_iter: int = 100
    learning_rate: float = 0.01
    
    # Baseline parameters
    user_knn_k: int = 50
    item_knn_k: int = 50
    min_support: int = 5
    
    # General
    random_seed: int = 42
    verbose: bool = True


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    
    k_values: list = None
    metrics: list = None
    
    def __post_init__(self):
        if self.k_values is None:
            self.k_values = [5, 10, 20]
        if self.metrics is None:
            self.metrics = ['precision', 'recall', 'map', 'ndcg', 'hit_rate']


@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    
    data: DataConfig
    model: ModelConfig
    evaluation: EvaluationConfig
    
    # Experiment metadata
    experiment_name: str = "svd_plus_plus_experiment"
    output_dir: str = "results"
    save_model: bool = True
    save_predictions: bool = True


class ConfigManager:
    """Configuration manager for loading and saving configs."""
    
    @staticmethod
    def load_config(config_path: str) -> ExperimentConfig:
        """Load configuration from YAML file.
        
        Args:
            config_path: Path to configuration file.
            
        Returns:
            Experiment configuration object.
        """
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Convert nested dictionaries to dataclass instances
        data_config = DataConfig(**config_dict.get('data', {}))
        model_config = ModelConfig(**config_dict.get('model', {}))
        evaluation_config = EvaluationConfig(**config_dict.get('evaluation', {}))
        
        # Create experiment config
        experiment_config = ExperimentConfig(
            data=data_config,
            model=model_config,
            evaluation=evaluation_config,
            **config_dict.get('experiment', {})
        )
        
        logger.info(f"Loaded configuration from {config_path}")
        return experiment_config
    
    @staticmethod
    def save_config(config: ExperimentConfig, config_path: str) -> None:
        """Save configuration to YAML file.
        
        Args:
            config: Experiment configuration object.
            config_path: Path to save configuration file.
        """
        config_dict = asdict(config)
        
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
        
        logger.info(f"Saved configuration to {config_path}")
    
    @staticmethod
    def create_default_config() -> ExperimentConfig:
        """Create default configuration.
        
        Returns:
            Default experiment configuration.
        """
        return ExperimentConfig(
            data=DataConfig(),
            model=ModelConfig(),
            evaluation=EvaluationConfig()
        )
