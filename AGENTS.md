# Repository Guidelines

## Project Structure & Module Organization

`backend/app/` contains the FastAPI service: `api/routes/` defines endpoints, `cv/` handles detection and tracking, `services/` evaluates rules, and `db/` holds persistence. SQL migrations are in `backend/migrations/`; tests are in `backend/tests/`. The Next.js app lives in `frontend/src/app/`, with shared components in `frontend/src/components/` and API helpers in `frontend/src/lib/`. Product traceability notes are in `requirements/`; model weights and generated media are separate from source code.

## Build, Test, and Development Commands

- `docker compose up --build`: build and start PostgreSQL, the API on port 8000, and the web app on port 3000. Check the model file mounts in `docker-compose.yml` first.
- `docker compose exec backend pytest -q tests`: run the backend test suite inside the service image.
- `cd frontend && npm ci && npm run dev`: install locked dependencies and start Next.js locally on port 3000.
- `cd frontend && npm run build`: type-check and build the production frontend.
- `PYTHONPATH=backend python3 backend/scripts/test_video_pipeline.py --video /path/to/clip.mp4 --camera CAM_01`: run an offline video check against one clip.

## Coding Style & Naming Conventions

Use four spaces in Python and existing snake_case module, function, and test names. Keep API handlers in `api/routes/` and CV logic in `cv/`. Use two-space indentation, semicolons, and PascalCase component names in TypeScript/TSX; route files follow Next.js `page.tsx` conventions. TypeScript strict mode is enabled. No formatter or ESLint configuration is checked in, so match nearby code and use the frontend build as a check.

## Testing Guidelines

Add pytest cases to `backend/tests/test_*.py` with `test_*` functions for changed backend behavior. Cover API outcomes and CV state transitions when relevant. Run the backend suite and frontend build before proposing a change. There is no stated coverage threshold or frontend test suite.

## Commit & Pull Request Guidelines

Git history is unavailable in this directory, so no existing commit format can be verified. Use short, imperative subjects such as `Fix camera event filtering`. Pull requests should explain the behavior changed, note the commands run, link the relevant issue or requirement, and include screenshots for visible UI changes.

## Configuration & Assets

Keep credentials and local paths out of new source changes. `docker-compose.yml` currently contains development database credentials and a machine-specific model mount; adjust these for your environment. Avoid committing generated `backend/media/` files or new large model weights unless they are intentionally part of the deliverable.
