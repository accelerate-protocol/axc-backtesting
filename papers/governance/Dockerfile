# ---------- Build stage ----------
FROM node:22-alpine AS builder

WORKDIR /app

# Install Python only for splitfile.py
RUN apk add --no-cache python3 py3-pip

# Install build dependencies (mystmd)
RUN pip install --no-cache-dir --break-system-packages mystmd

# Copy source files
COPY source.md splitfile.py axc.png ./
RUN mkdir en zh
COPY axc.png ./en/
COPY axc.png ./zh/

# Split source into language directories
RUN ./splitfile.py source.md --delimiter "%%" --overwrite --lang en && \
    ./splitfile.py source.md --delimiter "%%" --overwrite --lang zh

# Build HTML for both languages
RUN cd en && npx mystmd build --html && cd .. && \
    cd zh && npx mystmd build --html && cd ..

# ---------- Runtime stage ----------
FROM alpine:latest

# Install nginx
RUN apk add --no-cache nginx

# Copy nginx config (goes inside http context)
COPY nginx.conf /etc/nginx/http.d/default.conf

# Copy built HTML files
COPY --from=builder /app/en/_build/html /usr/share/nginx/html/en
COPY --from=builder /app/zh/_build/html /usr/share/nginx/html/zh

# Expose ports
EXPOSE 3000 3001

# Start nginx
CMD ["nginx", "-g", "daemon off;"]