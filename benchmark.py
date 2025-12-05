import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from pygam import LinearGAM, s, l

# skpro imports
from skpro.regression.residual import ResidualDouble
from skpro.metrics import CRPS
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def load_data():
    print("Loading California Housing dataset...")
    data = fetch_california_housing(as_frame=True)
    X = data.data
    y = data.target
    
    # Subsample if too large for quick benchmarking (California is ~20k, which is fine)
    # But to ensure speed for this demo, we'll use full dataset as it's manageable.
    
    return X, y

def get_models():
    # Define base models
    # We need to wrap them to make them probabilistic using skpro's ResidualDouble
    # ResidualDouble fits the base estimator for the mean, and a second estimator for the variance of residuals.
    # We will use the same estimator class for variance estimation for simplicity, or a simpler one.
    
    models = {}
    
    # Linear Models
    models['LinearRegression'] = ResidualDouble(LinearRegression())
    models['Ridge'] = ResidualDouble(Ridge())
    models['Lasso'] = ResidualDouble(Lasso())
    
    # Tree-based Models
    # Using fewer estimators for speed in this demo, increase for production
    rf_params = {'n_estimators': 50, 'n_jobs': -1, 'random_state': 42}
    gb_params = {'n_estimators': 50, 'random_state': 42}
    xgb_params = {'n_estimators': 50, 'n_jobs': 1, 'random_state': 42, 'verbosity': 0}
    
    models['RandomForest'] = ResidualDouble(RandomForestRegressor(**rf_params))
    models['GradientBoosting'] = ResidualDouble(GradientBoostingRegressor(**gb_params))
    models['XGBoost'] = ResidualDouble(XGBRegressor(**xgb_params))
    
    # GAM
    # pyGAM is not perfectly sklearn compatible out of the box for cloning in some versions.
    # We'll create a simple wrapper to ensure it plays nice with skpro if needed.
    # But first, let's try to define a GAM that automatically selects terms.
    # Since we don't know the features perfectly beforehand in a generic script, 
    # we usually define terms. For California housing (8 features), we can use s() for all.
    
    class SklearnGAM(LinearGAM):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
        
        def fit(self, X, y, **kwargs):
            # pyGAM expects X to be numpy array
            if isinstance(X, pd.DataFrame):
                X = X.values
            if isinstance(y, pd.Series):
                y = y.values
            
            # Define terms if not defined (simple heuristic: spline for all)
            if self.terms is None:
                # This is a bit hacky, pyGAM usually needs terms defined in __init__
                # But we can construct them here based on X.shape[1]
                # However, LinearGAM() default is to fit splines to all features if not specified? 
                # No, default is Intercept.
                # Let's just pre-define terms for California Housing specifically or use a generic strategy.
                pass
            return super().fit(X, y, **kwargs)

        def predict(self, X):
            if isinstance(X, pd.DataFrame):
                X = X.values
            return super().predict(X)
            
        def get_params(self, deep=True):
            return {} # minimal implementation to satisfy sklearn clone if needed
            
        def set_params(self, **params):
            return self

    # For California Housing, we know there are 8 features.
    # 0: MedInc, 1: HouseAge, 2: AveRooms, 3: AveBedrms, 4: Population, 5: AveOccup, 6: Latitude, 7: Longitude
    # We'll use splines for all.
    gam_terms = s(0) + s(1) + s(2) + s(3) + s(4) + s(5) + s(6) + s(7)
    
    # We need a robust wrapper because ResidualDouble will clone the estimator.
    # pyGAM's sklearn compatibility is limited. 
    # Instead of wrapping pyGAM in ResidualDouble (which might fail due to cloning),
    # We will treat GAM separately or use a custom wrapper that handles cloning.
    # For simplicity in this script, we will implement a custom Skpro-like wrapper for GAM 
    # OR just use a simple sklearn wrapper.
    
    from sklearn.base import BaseEstimator, RegressorMixin
    
    class PyGAMWrapper(BaseEstimator, RegressorMixin):
        def __init__(self, n_splines=25, lam=0.6):
            self.n_splines = n_splines
            self.lam = lam
            self.model = None
            self.terms = None
            
        def fit(self, X, y):
            # Create terms dynamically
            n_features = X.shape[1]
            # Simple heuristic: spline for all features
            self.terms = s(0, n_splines=self.n_splines, lam=self.lam)
            for i in range(1, n_features):
                self.terms += s(i, n_splines=self.n_splines, lam=self.lam)
            
            self.model = LinearGAM(self.terms)
            
            # pyGAM expects numpy arrays
            if isinstance(X, pd.DataFrame):
                X = X.values
            if isinstance(y, pd.Series):
                y = y.values
                
            self.model.fit(X, y)
            return self
            
        def predict(self, X):
            if isinstance(X, pd.DataFrame):
                X = X.values
            return self.model.predict(X)
            
        def get_params(self, deep=True):
            return {'n_splines': self.n_splines, 'lam': self.lam}
            
        def set_params(self, **params):
            for key, value in params.items():
                setattr(self, key, value)
            return self
            
    models['GAM'] = ResidualDouble(PyGAMWrapper())

    return models

def evaluate_models(X, y, models, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    results = []
    
    # Metrics
    # mae_scorer = MeanAbsoluteError()
    # rmse_scorer = MeanSquaredError(square_root=True)
    crps_scorer = CRPS()
    
    print(f"Starting evaluation with {n_splits} folds...")
    
    for name, model in models.items():
        print(f"Evaluating {name}...")
        fold_metrics = {'MAE': [], 'RMSE': [], 'CRPS': [], 'Coverage': [], 'Runtime': []}
        
        for fold_idx, (train_index, test_index) in enumerate(kf.split(X)):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]
            
            # Scaling for Linear and GAM models (Tree models don't strictly need it but it's fine)
            # Ideally we should pipeline this, but explicit is fine here.
            scaler = StandardScaler()
            X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
            X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
            
            start_time = time.time()
            try:
                model.fit(X_train_scaled, y_train)
                
                # skpro predict_proba returns a distribution
                y_pred_dist = model.predict_proba(X_test_scaled)
                
                # Point predictions (mean)
                # y_pred_dist.mean() returns a DataFrame (N, 1) usually
                y_pred_mean = y_pred_dist.mean()
                if isinstance(y_pred_mean, pd.DataFrame):
                    y_pred_mean = y_pred_mean.iloc[:, 0]
                
                runtime = time.time() - start_time
                
                # Calculate metrics
                # Note: skpro metrics take (y_true, y_pred_dist)
                mae = mean_absolute_error(y_test, y_pred_mean)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred_mean))
                crps = crps_scorer(y_test, y_pred_dist)
                
                # Coverage (95%)
                # skpro distributions have quantile method
                lower = y_pred_dist.quantile(0.025)
                upper = y_pred_dist.quantile(0.975)
                
                # Ensure lower/upper are Series/Arrays matching y_test
                if isinstance(lower, pd.DataFrame): lower = lower.iloc[:, 0]
                if isinstance(upper, pd.DataFrame): upper = upper.iloc[:, 0]
                
                coverage = np.mean((y_test >= lower) & (y_test <= upper))
                
                fold_metrics['MAE'].append(mae)
                fold_metrics['RMSE'].append(rmse)
                fold_metrics['CRPS'].append(crps)
                fold_metrics['Coverage'].append(coverage)
                fold_metrics['Runtime'].append(runtime)
                
            except Exception as e:
                print(f"Error evaluating {name} on fold {fold_idx}: {e}")
                import traceback
                traceback.print_exc()
                # Append NaNs or handle error
                fold_metrics['MAE'].append(np.nan)
                fold_metrics['RMSE'].append(np.nan)
                fold_metrics['CRPS'].append(np.nan)
                fold_metrics['Coverage'].append(np.nan)
                fold_metrics['Runtime'].append(np.nan)
        
        # Store results
        for i in range(n_splits):
            results.append({
                'Model': name,
                'Fold': i,
                'MAE': fold_metrics['MAE'][i],
                'RMSE': fold_metrics['RMSE'][i],
                'CRPS': fold_metrics['CRPS'][i],
                'Coverage': fold_metrics['Coverage'][i],
                'Runtime': fold_metrics['Runtime'][i]
            })
            
    return pd.DataFrame(results)

def plot_results(results_df, X, y, models):
    # 1. Bar plot of average metrics
    avg_metrics = results_df.groupby('Model')[['MAE', 'RMSE', 'CRPS', 'Coverage', 'Runtime']].mean().reset_index()
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.barplot(x='Model', y='MAE', data=avg_metrics)
    plt.title('Average MAE by Model')
    plt.xticks(rotation=45)
    
    plt.subplot(1, 2, 2)
    sns.barplot(x='Model', y='RMSE', data=avg_metrics)
    plt.title('Average RMSE by Model')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('metrics_bar_plot.png')
    
    # 2. Boxplots
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    sns.boxplot(x='Model', y='MAE', data=results_df)
    plt.title('MAE Distribution')
    plt.xticks(rotation=45)
    
    plt.subplot(1, 3, 2)
    sns.boxplot(x='Model', y='CRPS', data=results_df)
    plt.title('CRPS Distribution')
    plt.xticks(rotation=45)
    
    plt.subplot(1, 3, 3)
    sns.boxplot(x='Model', y='Coverage', data=results_df)
    plt.title('Coverage (95% CI)')
    plt.axhline(0.95, color='r', linestyle='--')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('metrics_boxplot.png')
    
    # 3. Scatter plot (Pred vs True) for top 3 models (by RMSE)
    top_models = avg_metrics.sort_values('RMSE').head(3)['Model'].tolist()
    
    # We need to refit/predict once to get points for plotting
    # Just use a simple train/test split for this visualization
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    
    plt.figure(figsize=(15, 5))
    for i, name in enumerate(top_models):
        model = models[name]
        model.fit(X_train_scaled, y_train)
        
        # Get point predictions
        # skpro predict returns point predictions (Series/Array)
        y_pred = model.predict(X_test_scaled)
        
        # If it somehow returns a distribution (unlikely for predict), take mean
        if hasattr(y_pred, 'mean') and not isinstance(y_pred, (pd.Series, np.ndarray, list)):
             y_pred = y_pred.mean()
             
        # Ensure 1D array
        if isinstance(y_pred, pd.DataFrame):
            y_pred = y_pred.iloc[:, 0]
        
        plt.subplot(1, 3, i+1)
        plt.scatter(y_test, y_pred, alpha=0.3, s=10)
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
        plt.title(f'{name}: Pred vs True')
        plt.xlabel('True Values')
        plt.ylabel('Predicted Values')
        
    plt.tight_layout()
    plt.savefig('pred_vs_true.png')

def main():
    X, y = load_data()
    models = get_models()
    results_df = evaluate_models(X, y, models)
    
    print("\nSummary Table:")
    summary = results_df.groupby('Model')[['MAE', 'RMSE', 'CRPS', 'Coverage', 'Runtime']].mean()
    print(summary)
    
    plot_results(results_df, X, y, models)
    print("\nPlots saved as png files.")
    
    # Identify best model
    best_model = summary['RMSE'].idxmin()
    print(f"\nBest performing model (by RMSE): {best_model}")

if __name__ == "__main__":
    main()
