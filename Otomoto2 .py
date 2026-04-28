
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# 1. DATA PREPARATION
def prepare_otomoto_data(csv_path):
    # Load the automotive dataset provided
    df = pd.read_csv(csv_path)

    # Feature selection: Clicks, search frequency, price_delta, tenure, etc.
    # Drop irrelevant columns like UserID for the ANN
    X = df.drop(['segment', 'user_id'], axis=1, errors='ignore')
    y = df['segment']

    # Encode segments: (Transactional, Enthusiast, Researcher, Investor)
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    # Split and Scale
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, len(np.unique(y_encoded))

# 2. THE ANN ARCHITECTURE
def build_otomoto_engine(input_shape, num_classes):
    model = models.Sequential([
        # Input + First Hidden Layer
        layers.Dense(32, activation='relu', input_shape=(input_shape,)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        # Second Hidden Layer (for complex intent patterns)
        layers.Dense(16, activation='relu'),

        # Output Layer (Softmax for multi-class segmentation)
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

# 3. COMPARATIVE OPTIMIZATION LOOP
def train_with_optimizers(X_train, y_train, X_test, y_test, num_classes):
    # Define our three "Gears" (Optimizers)
    opt_configs = {
        "Adam": optimizers.Adam(learning_rate=0.001),
        "RMSprop": optimizers.RMSprop(learning_rate=0.001),
        "SGD_Momentum": optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
    }

    results = {}

    for name, opt in opt_configs.items():
        print(f"\n--- Training with {name} Optimizer ---")
        model = build_otomoto_engine(X_train.shape[1], num_classes)
        model.compile(optimizer=opt,
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])

        history = model.fit(X_train, y_train,
                            epochs=50,
                            batch_size=64,
                            validation_data=(X_test, y_test),
                            verbose=0) # Set to 1 to see progress

        val_acc = history.history['val_accuracy'][-1]
        results[name] = val_acc
        print(f"{name} Final Validation Accuracy: {val_acc:.4f}")

    return results

if __name__ == "__main__":
    # Path to your uploaded data
    data_path = 'otomoto_customer_data.csv'

    X_train, X_test, y_train, y_test, classes = prepare_otomoto_data(data_path)
    final_report = train_with_optimizers(X_train, y_train, X_test, y_test, classes)