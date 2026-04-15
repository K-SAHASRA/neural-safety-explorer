# Neural Safety Explorer

This is a browser-based interactive prototype for presenting model behavior, layer activity, and a simplified safety verdict.

## What It Is

- A working interactive demo
- Runs entirely in the browser as a static site
- Suitable for live classroom presentation

## What It Is Not

- Not yet a paper-faithful implementation of TorchLean
- Not a production verifier
- Not using a real formal proof backend

Right now, the app uses:

- a toy 2D neural network
- interval-style bound propagation
- sampled counterexample search
- interactive neuron inspection

## Files

- `index.html`
- `styles.css`
- `app.js`

## Run Locally

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000`.

## Deploy Publicly

Because this is a static site, the easiest options are:

### Option 1: Vercel

1. Push this folder to a GitHub repository.
2. Go to Vercel.
3. Import the repository.
4. Deploy with the default static settings.

No build step is required.

### Option 2: GitHub Pages

1. Push this folder to a GitHub repository.
2. In the repo settings, enable GitHub Pages.
3. Serve from the main branch root.

### Option 3: Netlify

1. Push this folder to GitHub.
2. Import the repo in Netlify.
3. Publish the site with no build command and `.` as the publish directory.

## Recommended Next Step

If you want a classroom-shareable URL quickly, deploy this on Vercel.

If you want the demo to match the paper more closely, the next stage is replacing the toy network and simplified safety logic with a real model plus a stronger verifier.
