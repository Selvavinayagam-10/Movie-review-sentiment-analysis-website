# Flask web application for movie review sentiment analysis
# This app loads a pre-trained Naive Bayes model and predicts sentiment

from flask import Flask, render_template, request, jsonify
import pickle
import os

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
# The model is saved as a pickle file from train_model.py
model_filename = 'sentiment_model.pkl'

# Check if model exists, if not show warning
if not os.path.exists(model_filename):
    print(f"ERROR: Model file '{model_filename}' not found!")
    print("Please run 'python train_model.py' first to train and save the model.")
else:
    # Load the pre-trained model
    with open(model_filename, 'rb') as file:
        model = pickle.load(file)
    print(f"Model loaded successfully from '{model_filename}'")


@app.route('/')
def home():
    """
    Route for the home page
    Renders the index.html template
    """
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Route to handle sentiment prediction
    Accepts POST requests with JSON data containing the review text
    Returns JSON with prediction result
    """
    try:
        # Get the review from the request
        data = request.get_json()
        review = data.get('review', '').strip()
        
        # Validate input
        if not review:
            return jsonify({
                'success': False,
                'error': 'Please enter a movie review'
            })
        
        # Check if model is loaded
        if 'model' not in globals():
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please run train_model.py first'
            })
        
        # Make prediction
        # prediction[0] returns the predicted class (1 for positive, 0 for negative)
        prediction = model.predict([review])[0]
        
        # Get prediction probability
        # probabilities[0][0] = probability of negative, probabilities[0][1] = probability of positive
        probabilities = model.predict_proba([review])[0]
        
        # Convert prediction to sentiment text
        sentiment = "Positive" if prediction == 1 else "Negative"
        confidence = max(probabilities) * 100  # Convert to percentage
        
        return jsonify({
            'success': True,
            'sentiment': sentiment,
            'confidence': f"{confidence:.2f}%"
        })
    
    except Exception as e:
        # Return error message if something goes wrong
        return jsonify({
            'success': False,
            'error': f'Error: {str(e)}'
        })


if __name__ == '__main__':
    # Run the Flask app in debug mode
    # debug=True enables auto-reload and better error messages
    # host='127.0.0.1' means the app runs only on your local machine
    # port=5000 is the port number
    app.run(debug=True, host='127.0.0.1', port=5000)
