import numpy as np

class SimpleLinearRegression:
    def __init__(self, lr=0.01, n_iters=1000):
        self.w = 0 # slope
        self.b = 0 # intercept (bias)
        self.lr = lr 
        self.n_iters = n_iters
        self.loss_history = []
    
    def fit(self, X, y):
        for i in range(self.n_iters):
            y_pred = self.predict(X)
            self.loss_history.append(self._compute_loss(y, y_pred))
            new_b = self.b - self.lr * np.mean(y_pred - y)
            self.w = self.w - self.lr * np.mean((y_pred - y) * X)
            self.b = new_b
    
    def predict(self, X):
        y_pred = self.w * X + self.b # y_hat is a 1d numpy array
        return y_pred
    
    def score(self, X, y):
        y_pred = self.predict(X)
        y_bar = np.mean(y)
        SS_res = np.sum((y - y_pred) ** 2)
        SS_tot = np.sum((y - y_bar) ** 2)
        r_squared = 1 - (SS_res / SS_tot) # R^2 score
        return r_squared
    
    def _compute_loss(self, y, y_pred):
        mse = np.mean((y - y_pred) ** 2) # Mean Squared Error
        return mse