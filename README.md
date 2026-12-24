# majo.dev – personal site (draft)

Static site for Mario "Majo" Sevcik, Azure Integration Services freelancer in Prague.
Plain HTML/CSS/JS. Three.js is loaded from jsDelivr through an import map, so there's **no build step**.

```
index.html               page markup and content
styles.css               dark theme, Azure-blue accents, responsive layout
main.js                  Three.js hero (astronomical clock, scroll animation)
models/clock.glb         The clock model, compressed for the web
models/source/clock.py   Blender script that builds the model
staticwebapp.config.json Azure Static Web Apps headers and routing
```

## Preview locally

ES modules don't load from `file://`, so serve the folder:

```bash
cd majo-site
python -m http.server 8080
# open http://localhost:8080
```

## Deploy to Azure Static Web Apps

**Option A: GitHub Actions (recommended)**
1. Push this folder to a GitHub repo.
2. Azure Portal → *Create a resource* → **Static Web App** → Plan: **Free**.
3. Source: GitHub, pick the repo/branch. Build preset: **Custom**,
   App location: `/` (or the folder name), API location: empty, Output location: empty.
4. Azure adds a workflow to the repo. Every push to the branch then deploys.

**Option B: SWA CLI, no repo needed**
```bash
npm install -g @azure/static-web-apps-cli
swa deploy ./ --env production --deployment-token <token from the portal>
```

Custom domain: Static Web App → *Custom domains* → add a CNAME. The TLS certificate is free.

## GitHub Pages alternative
Settings → Pages → Deploy from branch → `/ (root)`. `staticwebapp.config.json` is ignored there.

## The clock
- The long hand shows the current time in Prague on a 24-hour dial, with noon at the top. The moon's phase and
  position follow the real lunar cycle, approximately. The sun hand and the zodiac ring are decorative.
- Scrolling takes the clock apart into layers, each labelled with an Azure service. The labels are in `index.html`.
- To change the model, edit `models/source/clock.py` and follow the commands at the top of that file.
- Glow, lighting and the running messages are made in `main.js`, not stored in the model.

## Notes / TODO
- Replace `your-email@example.com` in `index.html`.
- Project cards are **placeholders**. Swap in real write-ups, diagrams and repo links.
- The hero renders at the screen's full resolution, drops shadows and then glow if the device is slow, pauses when the tab is hidden or scrolled away, renders a single
  static frame with `prefers-reduced-motion`, and falls back to a CSS gradient if WebGL or the CDN is unavailable.
- If you add analytics or fonts from another domain, update the CSP in `staticwebapp.config.json`.
