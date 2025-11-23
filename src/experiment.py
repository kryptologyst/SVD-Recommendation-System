"""Main experiment runner for SVD++ recommendation system."""

import logging
import pandas as pd
from pathlib import Path
from typing import Dict, List
import json
import time

from .models import SVDPlusPlus, SVDPlusPlusConfig
from .baselines import PopularityRecommender, UserKNNRecommender, ItemKNNRecommender
from .evaluation import RecommendationEvaluator, generate_synthetic_data, split_data_temporal, split_data_random
from .config import ExperimentConfig, ConfigManager

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RecommendationExperiment:
    """Main experiment class for running recommendation experiments."""
    
    def __init__(self, config: ExperimentConfig):
        """Initialize experiment.
        
        Args:
            config: Experiment configuration.
        """
        self.config = config
        self.evaluator = RecommendationEvaluator(k_values=config.evaluation.k_values)
        self.results = {}
        
        # Create output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def run_experiment(self) -> Dict[str, Dict[str, float]]:
        """Run the complete recommendation experiment.
        
        Returns:
            Dictionary of results for each model.
        """
        logger.info(f"Starting experiment: {self.config.experiment_name}")
        
        # Generate or load data
        interactions = self._prepare_data()
        
        # Split data
        train_df, val_df, test_df = self._split_data(interactions)
        
        # Train and evaluate models
        models = self._get_models()
        
        for model_name, model in models.items():
            logger.info(f"Training and evaluating {model_name}...")
            
            # Train model
            start_time = time.time()
            model.fit(train_df)
            training_time = time.time() - start_time
            
            # Evaluate model
            start_time = time.time()
            metrics = self.evaluator.evaluate_model(model, test_df, train_df)
            evaluation_time = time.time() - start_time
            
            # Calculate additional metrics
            coverage_metrics = self.evaluator.calculate_coverage(model, test_df, train_df)
            diversity_metrics = self.evaluator.calculate_diversity(model, test_df)
            
            # Combine all metrics
            all_metrics = {
                **metrics,
                **coverage_metrics,
                **diversity_metrics,
                'training_time': training_time,
                'evaluation_time': evaluation_time
            }
            
            self.results[model_name] = all_metrics
            
            logger.info(f"{model_name} completed. Training time: {training_time:.2f}s, Evaluation time: {evaluation_time:.2f}s")
        
        # Save results
        self._save_results()
        
        # Print summary
        self._print_summary()
        
        return self.results
    
    def _prepare_data(self) -> pd.DataFrame:
        """Prepare data for the experiment.
        
        Returns:
            Interaction DataFrame.
        """
        logger.info("Preparing data...")
        
        # For now, generate synthetic data
        # In practice, you would load real data here
        interactions = generate_synthetic_data(
            n_users=self.config.data.n_users,
            n_items=self.config.data.n_items,
            n_interactions=self.config.data.n_interactions,
            rating_range=self.config.data.rating_range,
            random_seed=self.config.data.random_seed
        )
        
        logger.info(f"Data prepared: {len(interactions)} interactions")
        return interactions
    
    def _split_data(self, interactions: pd.DataFrame) -> tuple:
        """Split data into train/validation/test sets.
        
        Args:
            interactions: Interaction DataFrame.
            
        Returns:
            Tuple of (train_df, val_df, test_df).
        """
        logger.info("Splitting data...")
        
        if self.config.data.split_method == "temporal":
            train_df, val_df, test_df = split_data_temporal(
                interactions,
                test_size=self.config.data.test_size,
                val_size=self.config.data.val_size,
                min_interactions_per_user=self.config.data.min_interactions_per_user
            )
        else:
            train_df, val_df, test_df = split_data_random(
                interactions,
                test_size=self.config.data.test_size,
                val_size=self.config.data.val_size,
                min_interactions_per_user=self.config.data.min_interactions_per_user
            )
        
        return train_df, val_df, test_df
    
    def _get_models(self) -> Dict[str, object]:
        """Get models to train and evaluate.
        
        Returns:
            Dictionary of model name to model instance.
        """
        models = {}
        
        # SVD++ model
        svdpp_config = SVDPlusPlusConfig(
            embedding_dim=self.config.model.embedding_dim,
            reg_param=self.config.model.reg_param,
            n_iter=self.config.model.n_iter,
            learning_rate=self.config.model.learning_rate,
            random_seed=self.config.model.random_seed,
            verbose=self.config.model.verbose
        )
        models['SVD++'] = SVDPlusPlus(svdpp_config)
        
        # Baseline models
        models['Popularity'] = PopularityRecommender()
        models['UserKNN'] = UserKNNRecommender(
            k=self.config.model.user_knn_k,
            min_support=self.config.model.min_support
        )
        models['ItemKNN'] = ItemKNNRecommender(
            k=self.config.model.item_knn_k,
            min_support=self.config.model.min_support
        )
        
        return models
    
    def _save_results(self) -> None:
        """Save experiment results."""
        logger.info("Saving results...")
        
        # Save detailed results as JSON
        results_file = self.output_dir / f"{self.config.experiment_name}_results.json"
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        # Save summary as CSV
        summary_data = []
        for model_name, metrics in self.results.items():
            row = {'model': model_name}
            row.update(metrics)
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        summary_file = self.output_dir / f"{self.config.experiment_name}_summary.csv"
        summary_df.to_csv(summary_file, index=False)
        
        logger.info(f"Results saved to {self.output_dir}")
    
    def _print_summary(self) -> None:
        """Print experiment summary."""
        print("\n" + "="*80)
        print(f"EXPERIMENT SUMMARY: {self.config.experiment_name}")
        print("="*80)
        
        # Create summary table
        summary_data = []
        for model_name, metrics in self.results.items():
            row = {'Model': model_name}
            
            # Add key metrics
            for k in self.config.evaluation.k_values:
                row[f'NDCG@{k}'] = f"{metrics.get(f'ndcg@{k}', 0):.4f}"
                row[f'Precision@{k}'] = f"{metrics.get(f'precision@{k}', 0):.4f}"
                row[f'Recall@{k}'] = f"{metrics.get(f'recall@{k}', 0):.4f}"
            
            row['Coverage'] = f"{metrics.get('catalog_coverage', 0):.4f}"
            row['Diversity'] = f"{metrics.get('intra_list_diversity', 0):.4f}"
            row['Training Time'] = f"{metrics.get('training_time', 0):.2f}s"
            
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        print(summary_df.to_string(index=False))
        print("="*80)


def main():
    """Main function to run the experiment."""
    # Load configuration
    config = ConfigManager.create_default_config()
    
    # Run experiment
    experiment = RecommendationExperiment(config)
    results = experiment.run_experiment()
    
    return results


if __name__ == "__main__":
    main()
