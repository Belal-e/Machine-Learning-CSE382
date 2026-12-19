# Instructions to run
pip install -r requirements.txt (Install dependencies)

uvicorn src.backend_api.main:app --reload (run backend server)

cd .\frontend\
npm install (Once)
npm run dev (frontend on http://localhost:5173/)