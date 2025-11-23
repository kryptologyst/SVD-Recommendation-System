# SVD++ Recommendation System

An implementation of SVD++ (Singular Value Decomposition Plus Plus) for collaborative filtering with implicit feedback, featuring comprehensive evaluation metrics, baseline comparisons, and an interactive demo.

## Overview

SVD++ extends traditional SVD by incorporating implicit feedback (clicks, views, purchases) to improve recommendation quality, especially when explicit ratings are sparse. This implementation provides:

- **SVD++ Model**: Core matrix factorization with implicit feedback
- **Baseline Models**: Popularity, User-kNN, Item-kNN for comparison
- **Comprehensive Evaluation**: Precision@K, Recall@K, MAP@K, NDCG@K, Hit Rate, Coverage, Diversity
- **Interactive Demo**: Streamlit application for exploring recommendations
- **Production-Ready**: Type hints, configuration management, logging, testing

## Features

### Models
- **SVD++**: Matrix factorization with implicit feedback
- **Popularity**: Most popular items baseline
- **User-kNN**: User-based collaborative filtering
- **Item-kNN**: Item-based collaborative filtering

### Evaluation Metrics
- **Ranking Metrics**: Precision@K, Recall@K, MAP@K, NDCG@K, Hit Rate@K
- **Coverage Metrics**: Catalog coverage, item coverage
- **Diversity Metrics**: Intra-list diversity
- **Performance Metrics**: Training time, evaluation time

### Data Pipeline
- **Synthetic Data Generation**: Realistic interaction patterns with popularity bias
- **Temporal Splitting**: Time-aware train/validation/test splits
- **Random Splitting**: Alternative random splitting for comparison
- **Data Validation**: Minimum interaction requirements per user

## Installation

### Prerequisites
- Python 3.10+
- pip or conda

### Setup
```bash
# Clone the repository
git clone https://github.com/kryptologyst/SVD-Recommendation-System.git
cd SVD-Recommendation-System

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Run the Complete Experiment
```bash
python -m src.experiment
```

This will:
- Generate synthetic interaction data
- Train SVD++ and baseline models
- Evaluate all models with comprehensive metrics
- Save results to `results/` directory
- Print a summary comparison table

### 2. Launch Interactive Demo
```bash
streamlit run demo.py
```

The demo provides:
- Interactive model selection and user browsing
- Real-time recommendation generation
- Model comparison visualizations
- Item similarity analysis
- Data distribution plots

### 3. Use Individual Components
```python
from src.models import SVDPlusPlus, SVDPlusPlusConfig
from src.evaluation import RecommendationEvaluator, generate_synthetic_data

# Generate data
interactions = generate_synthetic_data(n_users=1000, n_items=500, n_interactions=10000)

# Train model
config = SVDPlusPlusConfig(embedding_dim=50, n_iter=100)
model = SVDPlusPlus(config)
model.fit(interactions)

# Generate recommendations
recommendations = model.recommend("user_0001", top_k=10)
print(recommendations)
```

## Project Structure

```
0346_SVD++_implementation/
├── src/                    # Source code modules
│   ├── __init__.py        # Package initialization
│   ├── models.py          # SVD++ model implementation
│   ├── baselines.py       # Baseline recommendation models
│   ├── evaluation.py      # Evaluation metrics and data utilities
│   ├── config.py          # Configuration management
│   └── experiment.py      # Main experiment runner
├── configs/               # Configuration files
│   └── default.yaml       # Default experiment configuration
├── data/                  # Data directory (generated)
├── results/               # Experiment results
├── tests/                 # Unit tests
├── notebooks/             # Jupyter notebooks
├── scripts/               # Utility scripts
├── assets/                # Static assets
├── demo.py                # Streamlit demo application
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

## Configuration

The system uses YAML configuration files for easy experimentation. Key parameters:

### Data Configuration
- `n_users`: Number of users in synthetic data
- `n_items`: Number of items in synthetic data
- `n_interactions`: Number of interactions to generate
- `test_size`: Fraction of data for testing
- `split_method`: "temporal" or "random" splitting

### Model Configuration
- `embedding_dim`: Dimension of user/item embeddings
- `reg_param`: L2 regularization parameter
- `n_iter`: Number of training iterations
- `learning_rate`: Learning rate for gradient descent

### Evaluation Configuration
- `k_values`: List of k values for top-k metrics
- `metrics`: List of metrics to compute

Example configuration:
```yaml
data:
  n_users: 1000
  n_items: 500
  test_size: 0.2

model:
  embedding_dim: 50
  reg_param: 0.01
  n_iter: 100

evaluation:
  k_values: [5, 10, 20]
```

## API Reference

### SVDPlusPlus Model

```python
from src.models import SVDPlusPlus, SVDPlusPlusConfig

# Initialize model
config = SVDPlusPlusConfig(embedding_dim=50, n_iter=100)
model = SVDPlusPlus(config)

# Train model
model.fit(interactions_df)

# Generate recommendations
recommendations = model.recommend(user_id, top_k=10)

# Get similar items
similar_items = model.get_similar_items(item_id, top_k=10)

# Get user profile
profile = model.get_user_profile(user_id)
```

### Evaluation

```python
from src.evaluation import RecommendationEvaluator

# Initialize evaluator
evaluator = RecommendationEvaluator(k_values=[5, 10, 20])

# Evaluate model
metrics = evaluator.evaluate_model(model, test_df, train_df)

# Calculate coverage
coverage = evaluator.calculate_coverage(model, test_df)

# Calculate diversity
diversity = evaluator.calculate_diversity(model, test_df)
```

## Data Format

The system expects interaction data in the following format:

| Column | Type | Description |
|--------|------|-------------|
| user_id | str/int | Unique user identifier |
| item_id | str/int | Unique item identifier |
| rating | float | Interaction rating (1.0-5.0) |
| timestamp | float | Interaction timestamp (seconds) |

Example:
```csv
user_id,item_id,rating,timestamp
user_0001,item_0001,4.5,1640995200.0
user_0001,item_0002,3.2,1640995800.0
user_0002,item_0001,5.0,1640996400.0
```

## Results and Metrics

### Ranking Metrics
- **Precision@K**: Fraction of recommended items that are relevant
- **Recall@K**: Fraction of relevant items that are recommended
- **MAP@K**: Mean Average Precision at K
- **NDCG@K**: Normalized Discounted Cumulative Gain at K
- **Hit Rate@K**: Fraction of users with at least one relevant recommendation

### Coverage Metrics
- **Catalog Coverage**: Fraction of items that can be recommended
- **Item Coverage**: Number of unique items recommended

### Diversity Metrics
- **Intra-list Diversity**: Average dissimilarity between recommended items

### Example Results
```
Model Comparison Results:
Model      NDCG@10  Precision@10  Recall@10  Coverage  Diversity
SVD++      0.3245   0.1234        0.0876     0.4567    0.7890
UserKNN    0.2987   0.1156        0.0823     0.4234    0.7654
ItemKNN    0.3123   0.1198        0.0854     0.4456    0.7789
Popularity 0.2567   0.0987        0.0701     0.1234    0.2345
```

## Testing

Run the test suite:
```bash
pytest tests/
```

Run with coverage:
```bash
pytest --cov=src tests/
```

## Development

### Code Style
The project uses Black for code formatting and Ruff for linting:

```bash
# Format code
black src/ tests/

# Lint code
ruff check src/ tests/
```

### Adding New Models
1. Inherit from `BaseRecommender` in `src/baselines.py`
2. Implement `fit()` and `recommend()` methods
3. Add to model dictionary in `src/experiment.py`

### Adding New Metrics
1. Add metric calculation method to `RecommendationEvaluator`
2. Include in `evaluate_model()` method
3. Update configuration schema if needed

## Performance Considerations

### Memory Usage
- User-item matrix: O(users × items)
- Embeddings: O((users + items) × embedding_dim)
- Similarity matrices: O(users²) or O(items²) for kNN models

### Training Time
- SVD++: O(iterations × interactions × embedding_dim)
- kNN models: O(users × items) for similarity calculation
- Popularity: O(interactions) for counting

### Recommendations
- Use smaller embedding dimensions for large datasets
- Consider approximate kNN for scalability
- Implement model checkpointing for long training runs

## Troubleshooting

### Common Issues

1. **Memory Error**: Reduce `embedding_dim` or use smaller dataset
2. **Slow Training**: Reduce `n_iter` or use smaller `k` values for kNN
3. **Poor Performance**: Increase `n_iter`, adjust `learning_rate`, or check data quality
4. **Import Errors**: Ensure all dependencies are installed and Python path is correct

### Debug Mode
Enable verbose logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## References

- Koren, Y. (2008). Factorization meets the neighborhood: a multifaceted collaborative filtering model. KDD '08.
- Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. Computer, 42(8), 30-37.
- Rendle, S. (2012). Factorization machines with libFM. ACM Transactions on Intelligent Systems and Technology, 3(3), 1-22.
# SVD-Recommendation-System
