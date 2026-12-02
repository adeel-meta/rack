# Operator console is a bundled Bun app (see start-console.sh), not plain Node.
FROM oven/bun:1-alpine
WORKDIR /app
COPY package.json ./
RUN bun install || true
COPY . .
RUN mkdir -p data
EXPOSE 8130
CMD ["bun", "server.js"]