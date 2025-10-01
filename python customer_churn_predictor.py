import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')


class ChurnPredictor:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.label_encoders = {}
        self.feature_names = []

    def load_data(self, url: str = None) -> pd.DataFrame:
        if url is None:
            # Using IBM's hosted version of the dataset
            url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

        print("📥 Loading dataset...")
        try:
            df = pd.read_csv(url)
            print(f"✅ Dataset loaded successfully! Shape: {df.shape}")
            return df
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            print("💡 You can download the dataset manually from:")
            print("   https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
            raise

    def explore_data(self, df: pd.DataFrame) -> None:
        print("\n" + "=" * 50)
        print("📊 DATA EXPLORATION")
        print("=" * 50)

        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")

        print("\n🔍 First 5 rows:")
        print(df.head())

        print("\n📈 Data types:")
        print(df.dtypes.value_counts())

        print("\n❓ Missing values:")
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("No missing values found!")

        print(f"\n🎯 Target variable distribution:")
        print(df['Churn'].value_counts())
        print(f"Churn rate: {df['Churn'].value_counts()['Yes'] / len(df) * 100:.1f}%")

    def preprocess_data(self, df: pd.DataFrame) -> tuple:
        print("\n" + "=" * 50)
        print("🔧 DATA PREPROCESSING")
        print("=" * 50)

        # Make a copy to avoid modifying original data
        df_processed = df.copy()

        # Handle missing values in TotalCharges (convert to numeric)
        print("🧹 Handling missing/invalid values...")
        df_processed['TotalCharges'] = pd.to_numeric(df_processed['TotalCharges'], errors='coerce')

        # Fill missing TotalCharges with median
        median_charges = df_processed['TotalCharges'].median()
        df_processed['TotalCharges'].fillna(median_charges, inplace=True)

        # Remove customerID as it's not useful for prediction
        df_processed = df_processed.drop('customerID', axis=1)

        # Separate features and target
        X = df_processed.drop('Churn', axis=1)
        y = df_processed['Churn']

        # Encode target variable (Yes/No -> 1/0)
        print("🎯 Encoding target variable...")
        le_target = LabelEncoder()
        y_encoded = le_target.fit_transform(y)

        # Identify categorical and numerical columns
        categorical_columns = X.select_dtypes(include=['object']).columns.tolist()
        numerical_columns = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

        print(f"📊 Found {len(categorical_columns)} categorical columns: {categorical_columns}")
        print(f"🔢 Found {len(numerical_columns)} numerical columns: {numerical_columns}")

        # Encode categorical variables
        print("🔤 Encoding categorical variables...")
        X_encoded = X.copy()

        for column in categorical_columns:
            le = LabelEncoder()
            X_encoded[column] = le.fit_transform(X[column])
            self.label_encoders[column] = le
            print(f"   ✅ Encoded {column}: {list(le.classes_)}")

        self.feature_names = X_encoded.columns.tolist()
        print(f"\n✨ Preprocessing complete! Final feature count: {len(self.feature_names)}")

        return X_encoded, y_encoded

    def train_model(self, X_train, X_test, y_train, y_test) -> float | int:
        print("\n" + "=" * 50)
        print("🤖 MODEL TRAINING")
        print("=" * 50)

        print("🌳 Training RandomForest model...")
        self.model.fit(X_train, y_train)

        # Make predictions
        y_pred = self.model.predict(X_test)

        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        print(f"✅ Model trained successfully!")
        print(f"🎯 Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

        # Display detailed classification report
        print("\n📊 Detailed Classification Report:")
        print(classification_report(y_test, y_pred,
                                    target_names=['No Churn', 'Churn']))

        # Feature importance
        self.display_feature_importance()

        # Confusion matrix
        self.plot_confusion_matrix(y_test, y_pred)

        return accuracy

    def display_feature_importance(self) -> None:
        print("\n🔝 Top 10 Most Important Features:")
        print("-" * 40)

        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
            print(f"{i:2d}. {row['feature']:<20} {row['importance']:.4f}")

    def plot_confusion_matrix(self, y_true, y_pred) -> None:
        print("\n📈 Generating confusion matrix plot...")

        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)

        # Create plot
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['No Churn', 'Churn'],
                    yticklabels=['No Churn', 'Churn'])
        plt.title('Confusion Matrix - Customer Churn Prediction')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')

        # Save plot
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("💾 Confusion matrix saved as 'confusion_matrix.png'")

    def predict_single_customer(self, customer_data: dict) -> tuple:
        # This would require encoding the input data using the stored label encoders
        # Implementation would depend on the specific use case
        pass


def main():
    print("🚀 Customer Churn Prediction Project")
    print("=" * 50)

    # Initialize predictor
    predictor = ChurnPredictor()

    # Step 1: Load data
    df = predictor.load_data()

    # Step 2: Explore data
    predictor.explore_data(df)

    # Step 3: Preprocess data
    X, y = predictor.preprocess_data(df)

    # Step 4: Split data into training and testing sets
    print("\n" + "=" * 50)
    print("🔄 SPLITTING DATA")
    print("=" * 50)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"📊 Training set: {X_train.shape[0]} samples")
    print(f"🧪 Test set: {X_test.shape[0]} samples")
    print(f"📏 Features: {X_train.shape[1]} columns")

    # Step 5: Train model and evaluate
    accuracy = predictor.train_model(X_train, X_test, y_train, y_test)

    # Summary
    print("\n" + "=" * 50)
    print("✨ PROJECT SUMMARY")
    print("=" * 50)
    print(f"📊 Dataset size: {df.shape[0]} customers")
    print(f"🎯 Final accuracy: {accuracy * 100:.2f}%")
    print(f"🌳 Model: RandomForest with {predictor.model.n_estimators} trees")
    print("📈 Confusion matrix plot saved!")

    print("\n🎉 Project completed successfully!")
    print("💡 Next steps you could try:")
    print("   - Experiment with different algorithms (XGBoost, SVM)")
    print("   - Perform hyperparameter tuning")
    print("   - Add more feature engineering")
    print("   - Try cross-validation for more robust evaluation")


if __name__ == "__main__":
    main()