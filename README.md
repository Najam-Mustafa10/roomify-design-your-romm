# Roomify Interior Design

AI-powered interior design web app — upload a room photo, get redesign suggestions, and manage projects.

## Requirements

- Node.js 18+ (recommended)
- npm

## Setup

1. Open the project folder:

```powershell
cd E:\roomifyinteriordesign.com-main\roomifyinteriordesign.com-main
```

2. Install dependencies:

```powershell
npm install --legacy-peer-deps
```

3. Create a `.env` file (copy from the example):

```powershell
copy .env.example .env
```

4. Fill in values in `.env` as needed (see **Environment variables** below).

## Run the system

Start the development server:

```powershell
npm run dev
```

Or:

```powershell
npm start
```

Then open in the browser:

**http://localhost:3000**

Default port is `3000` (override with `PORT` in `.env` if needed).

### If port 3000 is already in use

Stop whatever is using the port, then start again:

```powershell
Get-NetTCPConnection -LocalPort 3000 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }
npm run dev
```

## Other scripts

| Command | Description |
|---------|-------------|
| `npm run dev` | Start server (Express + Vite) |
| `npm start` | Same as `dev` |
| `npm run build` | Production frontend build |
| `npm run preview` | Preview production build |
| `npm run lint` | Typecheck with TypeScript |

## Environment variables

See `.env.example` for the full list. Common keys:

| Variable | Purpose |
|----------|---------|
| `HF_TOKEN` | Optional Hugging Face token (higher free FLUX/ZeroGPU quota) |
| `CF_ACCOUNT_ID` / `CF_API_TOKEN` | Optional Cloudflare Workers AI |
| `POLLINATIONS_API_KEY` | Optional Pollinations API for room analysis / edits |
| `APP_URL` | App URL (local: `http://localhost:3000`) |
| `SESSION_SECRET` | Secret for session cookies |
| `PORT` | Server port (default `3000`) |

Do not commit real API keys. Keep them only in `.env`.
