# EduMate 🎓🤖

AI-powered platform for *personalized, adaptive, and collaborative learning*.

## 🚀 Features

- **🔍 Personalized Recommendations**: KNN algorithms provide tailored learning content
- **📊 Mastery Prediction**: Regression and classification models predict student progress
- **👥 Peer Group Formation**: K-Means clustering creates optimal study groups
- **🧩 Explainable Insights**: SHAP and LIME provide transparent AI decisions

## 🛠 Tech Stack

### Backend
- **Python** with Flask (or FastAPI alternative)
- **scikit-learn** for machine learning
- **SHAP & LIME** for explainable AI
- **SQLAlchemy** ORM

### Database
- **PostgreSQL** or **MySQL**

### Frontend
- **HTML/CSS/JavaScript**
- **Bootstrap** for responsive design

## 📁 Project Structure

```
edumate/
├── app/                    # Main application code
│   ├── routes/            # API endpoints
│   ├── utils/             # Helper functions
│   └── __init__.py
├── models/                 # Database models
│   └── ml/                # Machine learning models
├── data/                  # Data storage
│   ├── raw/               # Raw datasets
│   └── processed/         # Processed data
├── static/                # Static assets
│   ├── css/
│   ├── js/
│   └── img/
├── templates/             # HTML templates
├── tests/                 # Test files
│   ├── unit/
│   └── integration/
├── config/                # Configuration files
├── migrations/            # Database migrations
├── requirements.txt       # Python dependencies
└── app.py                # Main application entry point
```

## 🔧 Setup & Installation

### Prerequisites
- Python 3.8+
- PostgreSQL or MySQL
- Git

### Installation Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd edumate
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your database credentials
   ```

5. **Initialize database**
   ```bash
   flask db init
   flask db migrate
   flask db upgrade
   ```

6. **Run the application**
   ```bash
   python app.py
   ```

## 🤖 ML Models

### 1. Recommendation Engine (KNN)
- Collaborative filtering for course recommendations
- Content-based filtering for learning materials

### 2. Mastery Prediction
- **Classification**: Skill mastery (beginner/intermediate/advanced)
- **Regression**: Performance score prediction

### 3. Peer Grouping (K-Means)
- Groups students based on learning patterns
- Considers skill levels and learning preferences

### 4. Explainable AI
- **SHAP**: Feature importance for predictions
- **LIME**: Local explanations for individual recommendations

## 📊 API Endpoints

```
GET    /api/recommendations/:user_id    # Get personalized recommendations
GET    /api/mastery/:user_id           # Get mastery predictions
GET    /api/groups/:user_id            # Get peer group suggestions
POST   /api/feedback                   # Submit learning feedback
GET    /api/explanations/:prediction_id # Get AI decision explanations
```

## 🧪 Testing

```bash
# Run all tests
pytest

# Run specific test categories
pytest tests/unit/
pytest tests/integration/

# With coverage
pytest --cov=app tests/
```

## 🔒 Environment Variables

```env
# Database
DATABASE_URL=postgresql://username:password@localhost:5432/edumate
# or for MySQL:
# DATABASE_URL=mysql+pymysql://username:password@localhost:3306/edumate

# Security
SECRET_KEY=your-secret-key-here
JWT_SECRET_KEY=your-jwt-secret-here

# ML Models
MODEL_PATH=models/ml/
```

## 📈 Future Enhancements

- [ ] Real-time learning analytics dashboard
- [ ] Mobile app integration
- [ ] Advanced NLP for content analysis
- [ ] Integration with LMS platforms
- [ ] Blockchain-based certification system

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Team

Built with ❤️ by the EduMate development team.

---

*Empowering education through intelligent technology* 🚀