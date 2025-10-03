"""
EduMate - AI-Powered Educational Platform
Main Flask application entry point
"""

from flask import Flask, render_template, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_cors import CORS
from flask_jwt_extended import JWTManager
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__)

# Configuration
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')
app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URL', 'sqlite:///edumate.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['JWT_SECRET_KEY'] = os.getenv('JWT_SECRET_KEY', 'jwt-secret-key-change-in-production')

# Initialize extensions
db = SQLAlchemy(app)
cors = CORS(app)
jwt = JWTManager(app)

# Import routes after app initialization to avoid circular imports
from app.routes import auth_routes, api_routes, main_routes

# Register blueprints
app.register_blueprint(main_routes.bp)
app.register_blueprint(auth_routes.bp, url_prefix='/auth')
app.register_blueprint(api_routes.bp, url_prefix='/api')

@app.route('/')
def index():
    """Main landing page"""
    return render_template('index.html')

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'EduMate API',
        'version': '1.0.0'
    })

@app.errorhandler(404)
def not_found(error):
    """404 error handler"""
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    """500 error handler"""
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Create database tables
    with app.app_context():
        db.create_all()
    
    # Run the application
    debug_mode = os.getenv('DEBUG', 'True').lower() == 'true'
    port = int(os.getenv('API_PORT', 5000))
    host = os.getenv('API_HOST', '127.0.0.1')
    
    app.run(host=host, port=port, debug=debug_mode)