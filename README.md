# 🎬 Movie Review Sentiment Analysis

A simple web application that analyzes the sentiment of movie reviews using Machine Learning. This project demonstrates how to build a Flask web application with Scikit-learn for sentiment analysis.

## Project Features

✅ **Sentiment Analysis** - Predicts if a review is Positive or Negative  
✅ **Confidence Score** - Shows how confident the model is in its prediction  
✅ **Beautiful UI** - Modern, responsive design with gradient backgrounds  
✅ **Beginner-Friendly** - Well-commented code explaining every part  
✅ **Machine Learning** - Uses Naive Bayes classifier from Scikit-learn  
✅ **Model Persistence** - Saves trained model using pickle  

## Project Structure

```
movie-sentiment-analysis/
├── app.py                 # Flask application (backend)
├── train_model.py         # Script to train and save the model
├── requirements.txt       # Python dependencies
├── templates/
│   └── index.html         # HTML template (frontend)
└── static/
    └── style.css          # CSS stylesheet
```

## How It Works

1. **Training Phase** (`train_model.py`):
   - Loads sample movie reviews with known sentiments
   - Uses TF-IDF to convert text to numerical features
   - Trains a Naive Bayes classifier
   - Saves the model as `sentiment_model.pkl`

2. **Application Phase** (`app.py`):
   - Loads the pre-trained model
   - Provides a web interface via Flask
   - Accepts user reviews and predicts sentiment
   - Returns the prediction with confidence score

3. **Frontend** (`index.html` + `style.css`):
   - User enters a movie review in a textarea
   - Clicks "Analyze Sentiment" button
   - JavaScript sends the review to the backend
   - Displays the prediction result on the page

## Installation & Setup

### Step 1: Open the project folder in VS Code
```bash
# Navigate to the project directory
cd "path/to/movie-sentiment-analysis"

# Open in VS Code
code .
```

### Step 2: Create a Virtual Environment (Recommended)
A virtual environment isolates project dependencies.

**On Windows (Command Prompt):**
```bash
python -m venv venv
venv\Scripts\activate
```

**On Windows (PowerShell):**
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Train the Model
This creates the `sentiment_model.pkl` file needed by the app.
```bash
python train_model.py
```

You should see output like:
```
Training the sentiment analysis model...
Model trained successfully!
Model saved as 'sentiment_model.pkl'

--- Testing the model ---
Review: 'I absolutely loved this movie!' -> Positive
Review: 'This was a terrible waste of time.' -> Negative
Review: 'Amazing film, highly recommended.' -> Positive
```

### Step 5: Run the Flask Application
```bash
python app.py
```

You should see output like:
```
Model loaded successfully from 'sentiment_model.pkl'
 * Running on http://127.0.0.1:5000
 * Debug mode: on
```

### Step 6: Open in Browser
- Open your web browser and go to: **http://127.0.0.1:5000**
- Or click on the link in the terminal output

## Using the Application

1. **Enter a Movie Review**: Type or paste your movie review in the textarea
2. **Click "Analyze Sentiment"**: The app will send your review to the backend
3. **View Results**: The model will predict if the review is:
   - **Positive** (green background) - positive sentiment
   - **Negative** (red background) - negative sentiment
   - Confidence score showing how sure the model is

### Example Reviews to Try

**Positive Reviews:**
- "This movie was absolutely fantastic! I loved every minute of it."
- "Excellent cinematography and outstanding performances by all actors."
- "One of the best films I've ever seen. Highly recommended!"

**Negative Reviews:**
- "Terrible movie. Complete waste of time and money."
- "Awful plot with bad acting throughout the entire film."
- "I hated this. Couldn't even finish watching it."

## Understanding the Code

### train_model.py
- **TfidfVectorizer**: Converts text into numbers that the ML model can understand
- **MultinomialNB**: A simple but effective machine learning algorithm
- **Pipeline**: Combines text processing and classification in one step
- **pickle**: Saves the trained model to a file

### app.py
- **Flask**: Web framework for creating the backend
- **@app.route('/')**: Serves the home page
- **@app.route('/predict')**: Handles sentiment predictions
- **jsonify**: Returns JSON responses to the frontend

### index.html
- **Form submission**: Sends review to backend via JavaScript fetch API
- **Display results**: Shows sentiment and confidence in real-time
- **Error handling**: Catches and displays error messages

### style.css
- **Gradient background**: Modern purple gradient
- **Animations**: Smooth transitions and loading spinner
- **Responsive design**: Works on desktop and mobile devices

## Technology Stack

- **Python 3.x** - Programming language
- **Flask** - Web framework for the backend
- **Scikit-learn** - Machine learning library
- **HTML5** - Frontend markup
- **CSS3** - Styling and animations
- **JavaScript** - Frontend interactivity

## Troubleshooting

### Port 5000 is already in use
Change the port in `app.py`:
```python
app.run(debug=True, host='127.0.0.1', port=5001)  # Change 5000 to 5001
```

### Model file not found error
Make sure you ran `train_model.py` before running `app.py`:
```bash
python train_model.py
python app.py
```

### Module not found errors
Make sure your virtual environment is activated and dependencies are installed:
```bash
pip install -r requirements.txt
```

### Changes to app.py don't show up
Flask's debug mode auto-reloads when files change. If it doesn't, restart the server:
1. Press `Ctrl+C` in the terminal
2. Run `python app.py` again

## Next Steps to Improve

1. **Add more training data** - The model learns better with more examples
2. **Use a real dataset** - Try the IMDB dataset from Kaggle
3. **Add confidence threshold** - Only predict if model is very confident
4. **Save user predictions** - Store predictions in a database
5. **Add rating prediction** - Instead of just positive/negative, predict 1-5 stars
6. **Improve UI** - Add charts, animations, or more styling

## License

This project is beginner-friendly and free to use and modify!

## Questions?

Refer to the comments in each file for detailed explanations of what each line of code does.
