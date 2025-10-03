"""
Main Routes
General application routes and pages
"""

from flask import Blueprint, render_template, jsonify

bp = Blueprint('main', __name__)

@bp.route('/')
def dashboard():
    """Main dashboard"""
    return render_template('dashboard.html')

@bp.route('/about')
def about():
    """About page"""
    return render_template('about.html')

@bp.route('/features')
def features():
    """Features page"""
    return render_template('features.html')