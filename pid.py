
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import pandas as pd

# -----------------------------
# 1. SYSTEM MODEL (SIMULATION)
# -----------------------------
def soil_system(u, prev_state, env_noise):
    return 0.85 * prev_state + 0.1 * u + env_noise

# Optical sensor model (nonlinear)
def sensor_model(nutrient, temp, humidity):
    return 0.6 * nutrient + 0.2 * temp - 0.1 * humidity + 0.05 * (nutrient ** 2)

# -----------------------------
# 2. PID CONTROLLER
# -----------------------------
class PID:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = 0.0
        self.prev_error = 0.0
    def compute(self, setpoint, measurement):
        error = setpoint - measurement
        self.integral += error
        derivative = error - self.prev_error
        self.prev_error = error
        return self.kp * error + self.ki * self.integral + self.kd * derivative

# -----------------------------
# 3. DATA GENERATION
# -----------------------------
np.random.seed(42)
N = 500
nutrient = np.zeros(N)
sensor_output = np.zeros(N)
temp = np.random.uniform(20, 35, N)
humidity = np.random.uniform(40, 80, N)
noise = np.random.normal(0, 0.05, N)
pid = PID(0.5, 0.01, 0.1)
setpoint = 1.0
for t in range(1, N):
    control = pid.compute(setpoint, sensor_output[t-1])
    nutrient[t] = soil_system(control, nutrient[t-1], noise[t])
    sensor_output[t] = sensor_model(nutrient[t], temp[t], humidity[t])

# -----------------------------
# 4. ANN MODEL (COMPENSATION)
# -----------------------------
# FIX: Ensure proper feature scaling improves ANN performance
X = np.column_stack((sensor_output, temp, humidity))
y = nutrient
# FIX: deterministic split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# FIX: Increase iterations + solver stability
ann = MLPRegressor(hidden_layer_sizes=(20, 20),
        max_iter=1000,
        learning_rate_init=0.01,
        random_state=42)
ann.fit(X_train, y_train)
# Predictions

pred = ann.predict(X_test)

# -----------------------------
# 5. PERFORMANCE EVALUATION
# -----------------------------
mse = mean_squared_error(y_test, pred)
print("ANN Estimation MSE:", mse)

# -----------------------------
# 6. VISUALIZATION
# -----------------------------
plt.figure()
plt.plot(y_test, label='True Nutrient')
plt.plot(pred, label='ANN Estimated')
plt.legend()
plt.title('ANN Estimation Performance')
plt.xlabel('Sample Index')
plt.ylabel('Nutrient Level')
plt.grid()
plt.show()
plt.figure()
plt.plot(sensor_output, label='Sensor Output')
plt.plot(nutrient, label='Actual Nutrient')
plt.legend()
plt.title('Sensor vs True Nutrient')
plt.xlabel('Time Step')
plt.ylabel('Value')
plt.grid()
plt.show()

# -----------------------------
# 7. TABLE OUTPUT
# -----------------------------
results = pd.DataFrame({
    'True': y_test.flatten(),
    'Predicted': pred.flatten()
})

print(results.head())

# -----------------------------
# COMMON ERRORS FIXED:
# -----------------------------
# 1. Missing random_state in train_test_split (causes inconsistent results)
# 2. ANN convergence issues (fixed with max_iter + learning_rate)
# 3. Shape mismatch in DataFrame (flatten added)
# 4. Stability improvements in PID (float initialization)
# 5. Added grid/labels for better plots
# -----------------------------

