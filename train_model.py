# Train and save the sentiment analysis model
# This script creates a Naive Bayes model trained on sample movie reviews

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import pickle

# Sample movie reviews for training
# Format: (review text, sentiment label - 1 for positive, 0 for negative)
training_data = [
    # Positive reviews
    ("This movie was absolutely fantastic! I loved every minute of it.", 1),
    ("Amazing film with brilliant acting and great storyline.", 1),
    ("One of the best movies I've ever seen. Highly recommended!", 1),
    ("Wonderful cinematography and outstanding performance.", 1),
    ("I really enjoyed this movie. It was entertaining and well done.", 1),
    ("Excellent movie! Worth watching. Great entertainment.", 1),
    ("This is a masterpiece. Simply beautiful and inspiring.", 1),
    ("Love this film! Best movie of the year.", 1),
    
    # Negative reviews
    ("Terrible movie. Waste of time and money.", 0),
    ("Awful film with bad acting and boring plot.", 0),
    ("I hated this movie. Could not finish watching it.", 0),
    ("Worst movie ever. Completely disappointed.", 0),
    ("Horrible cinematography and poor script.", 0),
    ("This movie is garbage. Totally not recommended.", 0),
    ("Boring, slow, and absolutely unwatchable.", 0),
    ("Absolutely dreadful. No plot, no action, nothing good.", 0),
]

# Separate reviews and labels
reviews = [text for text, _ in training_data]
labels = [label for _, label in training_data]

# Create a pipeline that combines text processing and model training
# TfidfVectorizer: converts text to numerical features
# MultinomialNB: Naive Bayes classifier
model_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english')),
    ('classifier', MultinomialNB())
])

# Train the model
print("Training the sentiment analysis model...")
model_pipeline.fit(reviews, labels)
print("Model trained successfully!")

# Save the model to a file for later use
model_filename = 'sentiment_model.pkl'
with open(model_filename, 'wb') as file:
    pickle.dump(model_pipeline, file)

print(f"Model saved as '{model_filename}'")

# Test the model with a few examples
print("\n--- Testing the model ---")
test_reviews = [
    "I absolutely loved this movie!",
    "This was a terrible waste of time.",
    "Amazing film, highly recommended."
]

for review in test_reviews:
    prediction = model_pipeline.predict([review])[0]
    sentiment = "Positive" if prediction == 1 else "Negative"
    print(f"Review: '{review}' -> {sentiment}")
