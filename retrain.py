import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

WORDS = ['begin','choose','connection','navigation',
         'next','previous','start','stop','hello','web']

X = np.load('my_data/X_webcam.npy')
y = np.load('my_data/y_webcam.npy')

X_flat = X.reshape(X.shape[0], -1)

X_train, X_test, y_train, y_test = train_test_split(
    X_flat, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(n_estimators=300, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print(f"✓ Accuracy: {accuracy_score(y_test, y_pred):.2%}")
print(classification_report(y_test, y_pred, target_names=WORDS))

joblib.dump(clf, 'lip_model_webcam.pkl')
print("✓ New model saved: lip_model_webcam.pkl")