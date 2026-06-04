Django Image Classifier

1. Create a virtual environment:
   python -m venv venv

2. Activate it on Windows:
   venv\Scripts\activate

3. Install dependencies:
   pip install -r requirements.txt

4. Run migrations:
   python manage.py migrate

5. Start the server:
   python manage.py runserver

The app will scan archive/Data/REAL and archive/Data/AI on first use if the dataset is available.
If the dataset is missing, it falls back to heuristic thresholds and warns the user on the result page.
