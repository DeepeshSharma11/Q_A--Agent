from flask import Flask
import os

print("Testing Flask application...")

# Check if templates folder exists
templates_path = os.path.join(os.path.dirname(__file__), 'templates')
index_path = os.path.join(templates_path, 'index.html')

if os.path.exists(templates_path):
    print(f"✅ Templates folder exists at: {templates_path}")
else:
    print(f"❌ Templates folder missing! Creating...")
    os.makedirs(templates_path, exist_ok=True)

if os.path.exists(index_path):
    print(f"✅ index.html exists")
else:
    print(f"❌ index.html missing! Please create it in {index_path}")

# Test Flask app creation
try:
    app = Flask(__name__)
    print("✅ Flask app created successfully")
except Exception as e:
    print(f"❌ Failed to create Flask app: {e}")

print("\n✅ Setup complete! Run 'python app.py' to start the server.")