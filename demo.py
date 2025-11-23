"""Streamlit demo application for SVD++ recommendation system."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging
from typing import Dict, List, Tuple

from src.models import SVDPlusPlus, SVDPlusPlusConfig
from src.baselines import PopularityRecommender, UserKNNRecommender, ItemKNNRecommender
from src.evaluation import generate_synthetic_data, split_data_temporal
from src.config import ConfigManager

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="SVD++ Recommendation System Demo",
    page_icon="🎯",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .recommendation-item {
        background-color: #ffffff;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin: 0.25rem 0;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load and cache synthetic data."""
    logger.info("Generating synthetic data...")
    interactions = generate_synthetic_data(
        n_users=500,
        n_items=200,
        n_interactions=5000,
        random_seed=42
    )
    
    train_df, val_df, test_df = split_data_temporal(interactions, test_size=0.2, val_size=0.1)
    
    return interactions, train_df, val_df, test_df


@st.cache_resource
def load_models(train_df):
    """Load and cache trained models."""
    logger.info("Training models...")
    
    models = {}
    
    # SVD++ model
    svdpp_config = SVDPlusPlusConfig(
        embedding_dim=20,
        reg_param=0.01,
        n_iter=50,
        learning_rate=0.01,
        random_seed=42,
        verbose=False
    )
    svdpp_model = SVDPlusPlus(svdpp_config)
    svdpp_model.fit(train_df)
    models['SVD++'] = svdpp_model
    
    # Baseline models
    popularity_model = PopularityRecommender()
    popularity_model.fit(train_df)
    models['Popularity'] = popularity_model
    
    user_knn_model = UserKNNRecommender(k=20, min_support=3)
    user_knn_model.fit(train_df)
    models['UserKNN'] = user_knn_model
    
    item_knn_model = ItemKNNRecommender(k=20, min_support=3)
    item_knn_model.fit(train_df)
    models['ItemKNN'] = item_knn_model
    
    return models


def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🎯 SVD++ Recommendation System Demo</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    This demo showcases the SVD++ (Singular Value Decomposition Plus Plus) recommendation system 
    with implicit feedback, compared against popular baseline methods.
    """)
    
    # Load data
    with st.spinner("Loading data and training models..."):
        interactions, train_df, val_df, test_df = load_data()
        models = load_models(train_df)
    
    # Sidebar
    st.sidebar.title("🎛️ Controls")
    
    # Model selection
    selected_model = st.sidebar.selectbox(
        "Select Model",
        ["SVD++", "Popularity", "UserKNN", "ItemKNN"],
        index=0
    )
    
    # User selection
    available_users = sorted(train_df['user_id'].unique())
    selected_user = st.sidebar.selectbox(
        "Select User",
        available_users,
        index=0
    )
    
    # Number of recommendations
    top_k = st.sidebar.slider("Number of Recommendations", 5, 20, 10)
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📊 Data Overview")
        
        # Data statistics
        col1_1, col1_2, col1_3, col1_4 = st.columns(4)
        
        with col1_1:
            st.metric("Total Users", len(interactions['user_id'].unique()))
        with col1_2:
            st.metric("Total Items", len(interactions['item_id'].unique()))
        with col1_3:
            st.metric("Total Interactions", len(interactions))
        with col1_4:
            avg_rating = interactions['rating'].mean()
            st.metric("Avg Rating", f"{avg_rating:.2f}")
        
        # Rating distribution
        st.subheader("📈 Rating Distribution")
        rating_counts = interactions['rating'].value_counts().sort_index()
        fig_rating = px.bar(
            x=rating_counts.index,
            y=rating_counts.values,
            title="Rating Distribution",
            labels={'x': 'Rating', 'y': 'Count'}
        )
        st.plotly_chart(fig_rating, use_container_width=True)
        
        # User activity
        st.subheader("👥 User Activity")
        user_interactions = train_df.groupby('user_id').size().reset_index(name='interactions')
        fig_user = px.histogram(
            user_interactions,
            x='interactions',
            title="User Interaction Distribution",
            labels={'interactions': 'Number of Interactions', 'count': 'Number of Users'}
        )
        st.plotly_chart(fig_user, use_container_width=True)
    
    with col2:
        st.subheader("🎯 Recommendations")
        
        # Get recommendations
        model = models[selected_model]
        recommendations = model.recommend(selected_user, top_k=top_k)
        
        st.markdown(f"**Top {top_k} recommendations for {selected_user} using {selected_model}:**")
        
        for i, (item_id, score) in enumerate(recommendations, 1):
            st.markdown(f"""
            <div class="recommendation-item">
                <strong>{i}. {item_id}</strong><br>
                <small>Score: {score:.3f}</small>
            </div>
            """, unsafe_allow_html=True)
        
        # User profile
        st.subheader("👤 User Profile")
        if hasattr(model, 'get_user_profile'):
            profile = model.get_user_profile(selected_user)
            if profile:
                st.write(f"**User ID:** {profile['user_id']}")
                st.write(f"**Bias:** {profile['bias']:.3f}")
                st.write(f"**Interactions:** {profile['n_interactions']}")
                st.write(f"**Embedding Norm:** {profile['embedding_norm']:.3f}")
        
        # User's interaction history
        user_interactions = train_df[train_df['user_id'] == selected_user]
        if len(user_interactions) > 0:
            st.subheader("📚 Interaction History")
            st.write(f"**Items interacted with:** {len(user_interactions)}")
            
            # Show top rated items
            top_rated = user_interactions.nlargest(5, 'rating')
            for _, row in top_rated.iterrows():
                st.write(f"• {row['item_id']} (Rating: {row['rating']:.1f})")
    
    # Model comparison section
    st.subheader("⚖️ Model Comparison")
    
    # Calculate metrics for all models
    comparison_data = []
    
    for model_name, model in models.items():
        recommendations = model.recommend(selected_user, top_k=top_k)
        user_test_items = set(test_df[test_df['user_id'] == selected_user]['item_id'])
        
        if len(user_test_items) > 0:
            recommended_items = [item_id for item_id, _ in recommendations]
            
            # Calculate precision@k
            relevant_recommended = len(set(recommended_items) & user_test_items)
            precision = relevant_recommended / top_k if top_k > 0 else 0
            
            # Calculate recall@k
            recall = relevant_recommended / len(user_test_items) if len(user_test_items) > 0 else 0
            
            comparison_data.append({
                'Model': model_name,
                'Precision@K': precision,
                'Recall@K': recall,
                'Recommendations': len(recommendations)
            })
    
    if comparison_data:
        comparison_df = pd.DataFrame(comparison_data)
        
        # Create comparison chart
        fig_comparison = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Precision@K', 'Recall@K'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        fig_comparison.add_trace(
            go.Bar(x=comparison_df['Model'], y=comparison_df['Precision@K'], name='Precision@K'),
            row=1, col=1
        )
        
        fig_comparison.add_trace(
            go.Bar(x=comparison_df['Model'], y=comparison_df['Recall@K'], name='Recall@K'),
            row=1, col=2
        )
        
        fig_comparison.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig_comparison, use_container_width=True)
        
        # Comparison table
        st.subheader("📋 Detailed Comparison")
        st.dataframe(comparison_df, use_container_width=True)
    
    # Item similarity section
    st.subheader("🔍 Item Similarity")
    
    # Item selection for similarity
    available_items = sorted(train_df['item_id'].unique())
    selected_item = st.selectbox(
        "Select Item for Similarity Analysis",
        available_items,
        index=0
    )
    
    if hasattr(models['SVD++'], 'get_similar_items'):
        similar_items = models['SVD++'].get_similar_items(selected_item, top_k=10)
        
        st.markdown(f"**Items similar to {selected_item}:**")
        
        for i, (item_id, similarity) in enumerate(similar_items, 1):
            st.write(f"{i}. {item_id} (Similarity: {similarity:.3f})")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>SVD++ Recommendation System Demo | Built with Streamlit</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
