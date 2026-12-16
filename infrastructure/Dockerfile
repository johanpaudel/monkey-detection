FROM python:3.12-slim
WORKDIR /app
COPY backend/requirements.lock /app/
RUN python -m pip install --no-cache-dir -r requirements.lock
COPY backend/ /app/backend/
USER 10001:10001
CMD ["python","-m","uvicorn","backend.app:create_app","--factory","--host","0.0.0.0","--port","8000","--no-access-log","--no-proxy-headers"]
